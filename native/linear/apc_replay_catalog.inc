    struct CatalogEntry { std::string key, w, material, record; };
    struct ExpertGroup { std::string material; std::vector<size_t> entries; };
    std::vector<CatalogEntry> entries;
    std::vector<ExpertGroup> groups;
    std::map<std::string, size_t> group_index;
    CatalogEntry entry;
    while (catalog >> entry.key >> entry.w >> entry.material >> entry.record) {
        auto [position, inserted] = group_index.emplace(entry.material, groups.size());
        if (inserted)
            groups.push_back({entry.material, {}});
        groups[position->second].entries.push_back(entries.size());
        entries.push_back(std::move(entry));
    }
    require(!catalog.bad() && !entries.empty(), "empty or unreadable APC catalog");

    struct FactorPath { std::string file, digest; };
    std::map<std::string, FactorPath> factors;
    if (role) {
        const auto directory = std::filesystem::path(argv[3]).parent_path();
        std::ifstream paths(directory / "lora_paths.tsv");
        require(bool(paths), "missing Edge LoRA paths");
        std::string line;
        while (std::getline(paths, line)) {
            const auto first = line.find('\t');
            const auto last = line.rfind('\t');
            require(first != std::string::npos && first != last, "invalid Edge LoRA path entry");
            factors.emplace(line.substr(0, first),
                            FactorPath{line.substr(first + 1, last - first - 1), line.substr(last + 1)});
        }
    }
    std::vector<std::promise<Item>> promises(entries.size());
    for (size_t index = 0; index < entries.size(); ++index)
        require(items.emplace(entries[index].key, promises[index].get_future().share()).second,
                "duplicate APC catalog key");

    struct WeightSlice {
        size_t slot, offset, rows, columns, stride;
        std::string path;
        bool padded;

        size_t bytes() const { return rows * columns * sizeof(uint16_t); }
    };
    auto load_cloud = [&](const ExpertGroup& group, std::vector<std::unique_ptr<Mapping>>& weights) {
        std::vector<WeightSlice> slices;
        for (size_t slot = 0; slot < group.entries.size(); ++slot) {
            const auto& row = entries[group.entries[slot]];
            WeightSlice slice{};
            slice.slot = slot;
            std::string encoding;
            std::ifstream view(row.w);
            require(bool(view >> encoding >> slice.path >> slice.offset >> slice.rows >> slice.columns >> slice.stride),
                    "invalid Cloud weight view: " + row.w);
            slice.padded = encoding == "BF16_REPLAY_DOWN";
            require(slice.rows == O && slice.stride == D &&
                        (slice.padded ? slice.columns == D / 2 : encoding == "BF16" && slice.columns == D),
                    "wrong Cloud weight slice shape: " + row.w);
            slices.push_back(std::move(slice));
        }
        std::sort(slices.begin(), slices.end(), [](const auto& left, const auto& right) {
            return std::tie(left.path, left.offset) < std::tie(right.path, right.offset);
        });
        // Coalesce adjacent slices only. A shard boundary or a gap starts
        // another read, so no unrouted weights are pulled into the buffer.
        for (size_t first = 0; first < slices.size();) {
            size_t last = first + 1;
            size_t offset = slices[first].offset;
            size_t end = offset + slices[first].bytes();
            while (last < slices.size() && slices[last].path == slices[first].path && slices[last].offset == end) {
                end += slices[last].bytes();
                ++last;
            }
            std::unique_ptr<uint16_t[]> raw(new uint16_t[(end - offset) / sizeof(uint16_t)]);
            std::ifstream input(slices[first].path, std::ios::binary);
            input.seekg(offset);
            require(bool(input.read(reinterpret_cast<char*>(raw.get()), end - offset)),
                    "incomplete Cloud weight read: " + slices[first].path);
            for (size_t index = first; index < last; ++index) {
                const auto& slice = slices[index];
                const auto* begin = raw.get() + (slice.offset - offset) / sizeof(uint16_t);
                weights[slice.slot] = std::make_unique<Mapping>(begin, slice.rows, slice.columns,
                                                               slice.stride, slice.padded ? 1 : 0);
            }
            first = last;
        }
    };

    // Prepare selected experts while the existing command stream consumes
    // ready tiles. Each role reads each of its routed material files once.
    const int loader_threads = omp_get_max_threads();
    auto loader = std::async(std::launch::async, [&] {
        #pragma omp parallel for num_threads(loader_threads) schedule(dynamic, 1)
        for (size_t group_index = 0; group_index < groups.size(); ++group_index) {
            const auto& group = groups[group_index];
            apc_replay::Tree material;
            const auto material_start = Clock::now();
            double parse_seconds = 0;
            double cloud_weight_seconds = 0;
            std::vector<std::unique_ptr<Mapping>> weights(group.entries.size());
            try {
                boost::property_tree::read_json(group.material, material);
                parse_seconds = seconds(material_start);
                if (!role) {
                    const auto weight_start = Clock::now();
                    load_cloud(group, weights);
                    cloud_weight_seconds = seconds(weight_start) / group.entries.size();
                }
            } catch (...) {
                for (size_t index : group.entries)
                    promises[index].set_exception(std::current_exception());
                continue;
            }
            std::map<std::string, std::shared_ptr<Mapping>> left_views;
            for (size_t slot = 0; slot < group.entries.size(); ++slot) {
                const size_t index = group.entries[slot];
                const auto& row = entries[index];
                try {
                    const auto& record = material.get_child(row.record);
                    Item item;
                    const auto pack_start = Clock::now();
                    item.material.reserve(D + 2 * O);
                    apc_replay::append_words(item.material, record, role ? "R_E" : "R_C", D);
                    apc_replay::append_words(item.material, record, role ? "P_E" : "P_C", O);
                    apc_replay::append_words(item.material, record, role ? "T_E" : "T_C", O);
                    item.material_load_seconds = seconds(pack_start) + parse_seconds / group.entries.size();
                    const auto weight_start = Clock::now();
                    if (!role) {
                        item.w = std::move(weights[slot]);
                    } else {
                        require(row.w == "-", "Edge catalog contains W0");
                        const auto& a = factors.at(apc_replay::catalog_key(record.get<std::string>("A_path")));
                        auto& left = left_views[a.digest];
                        if (!left)
                            left = std::make_shared<Mapping>(a.file, RANK * D, true);
                        item.a = left;
                        const auto& b = factors.at(apc_replay::catalog_key(record.get<std::string>("B_path")));
                        item.b = std::make_unique<Mapping>(b.file, O * RANK, true);
                    }
                    item.weight_load_seconds = role ? seconds(weight_start) : cloud_weight_seconds;
                    promises[index].set_value(std::move(item));
                } catch (...) {
                    promises[index].set_exception(std::current_exception());
                }
            }
        }
    });
    std::string key;
