// Local benchmark-only trusted dealer. R128 serialization follows the verified
// Demo dealer. Semi2k and P2 are independently sampled.
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
using Word = unsigned __int128;
using Words = std::vector<Word>;

Words random_words(size_t count) {
    static std::ifstream entropy("/dev/urandom", std::ios::binary);
    Words words(count);
    if (!entropy.read(reinterpret_cast<char*>(words.data()), count * sizeof(Word)))
        throw std::runtime_error("OS randomness unavailable");
    return words;
}

void dump(const fs::path& path, const Words& words, bool header = true) {
    std::ofstream out(path, std::ios::binary);
    const uint8_t signature[] = {10, 0, 0, 0, 0, 0, 0, 0, 90, 50, 94, 49, 50, 56, 128, 0, 0, 0};
    if (header) out.write(reinterpret_cast<const char*>(signature), sizeof(signature));
    if (!words.empty())
        out.write(reinterpret_cast<const char*>(words.data()), words.size() * sizeof(Word));
    out.close();
    if (!out) throw std::runtime_error("Could not write " + path.string());
}

void triples(const fs::path& cloud, const fs::path& edge, size_t count, bool header) {
    auto c = random_words(3 * count), e = random_words(3 * count);
    for (size_t j = 0; j < c.size(); j += 3)
        e[j + 2] = (c[j] + e[j]) * (c[j + 1] + e[j + 1]) - c[j + 2];
    dump(cloud, c, header);
    dump(edge, e, header);
}

void semi2k(const fs::path& directory, size_t bits, size_t products, size_t inputs) {
    fs::create_directories(directory);
    {
        auto c = random_words(bits), e = random_words(bits);
        for (size_t j = 0; j < bits; ++j) e[j] = (e[j] & 1) - c[j];
        dump(directory / "Bits-DR-P0", c);
        dump(directory / "Bits-DR-P1", e);
    }
    if (products)
        triples(directory / "Triples-DR-P0", directory / "Triples-DR-P1", products, true);
    for (int owner = 0; owner < 2; ++owner) {
        auto own = random_words(2 * inputs);
        Words other(inputs);
        for (size_t j = 0; j < inputs; ++j) other[j] = own[2 * j + 1] - own[2 * j];
        const auto suffix = "-" + std::to_string(owner);
        dump(directory / ("Inputs-DR-P" + std::to_string(owner) + suffix), own);
        dump(directory / ("Inputs-DR-P" + std::to_string(1 - owner) + suffix), other);
        dump(directory / ("Opens-DR-P" + std::to_string(owner)), {});
    }
}

void pwl(const fs::path& directory) {
    const auto cloud = directory / "cloud", edge = directory / "edge";
    fs::create_directories(cloud);
    fs::create_directories(edge);
    constexpr size_t size = 8192, dabits = 13 * size;
    triples(cloud / "triples.bin", edge / "triples.bin", 10 * size, false);
    auto c = random_words(dabits), e = random_words(dabits);
    std::vector<uint8_t> b0(dabits), b1(dabits);
    for (size_t j = 0; j < dabits; ++j) {
        b0[j] = e[j] & 1;
        b1[j] = (e[j] >> 1) & 1;
        e[j] = Word(b0[j] ^ b1[j]) - c[j];
    }
    for (int rank = 0; rank < 2; ++rank) {
        const auto path = (rank ? edge : cloud) / "dabits.bin";
        std::ofstream file(path, std::ios::binary);
        file.write(reinterpret_cast<const char*>((rank ? b1 : b0).data()), dabits);
        file.write(reinterpret_cast<const char*>((rank ? e : c).data()), dabits * sizeof(Word));
        file.close();
        if (!file) throw std::runtime_error("Could not write " + path.string());
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "p2") {
            pwl(argv[2]);
        } else if (argc == 6 && std::string(argv[1]) == "semi2k") {
            semi2k(argv[2], std::stoull(argv[3]), std::stoull(argv[4]), std::stoull(argv[5]));
        } else {
            throw std::runtime_error("Expected p2 DIRECTORY or semi2k DIRECTORY BITS TRIPLES INPUTS");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
