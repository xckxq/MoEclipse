"""Build the verified linear workers with release-local replay I/O adapters."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from readout import HERE


SOURCE = HERE / "native/linear"
WORKERS = ("apc_batch", "front_w0_batch")


def replace_one(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Verified worker source changed near {old[:70]!r}")
    return source.replace(old, new, 1)


def apc_source():
    source = (SOURCE / "apc_batch.cpp").read_text()
    first = source.index("std::string key,p,a,b,material;")
    stop = source.index("    require(!items.empty()", first)
    source = source[:first] + '\n#include "apc_replay_catalog.inc"\n' + source[stop:]
    for old, new in (
        ("std::unique_ptr<Mapping> w,a,b;std::vector<U> material;",
         "std::unique_ptr<Mapping> w,b; std::shared_ptr<Mapping> a; std::vector<U> material;"
         " double weight_load_seconds=0,material_load_seconds=0;"),
        ("std::map<std::string,Item> items;", "std::map<std::string,std::shared_future<Item>> items;"),
        ("auto& item=items.at(key);auto original=read<U>(input,rows*xs);",
         "const auto wait_start=Clock::now(); const auto& item=items.at(key).get();"
         " const auto load_wait=seconds(wait_start); auto original=read<U>(input,rows*xs);"),
        (r'<<",\"kernel_seconds\":"<<kernel',
         r'<<",\"weight_load_seconds\":"<<item.weight_load_seconds'
         r'<<",\"material_load_seconds\":"<<item.material_load_seconds'
         r'<<",\"load_wait_seconds\":"<<load_wait<<",\"kernel_seconds\":"<<kernel'),
        ('    close(fd);std::cout<<"FINISHED "', '    loader.get();\n    close(fd);std::cout<<"FINISHED "'),
    ):
        source = replace_one(source, old, new)
    return '#include <filesystem>\n#include <future>\n#include <tuple>\n#include "apc_replay_material.hpp"\n' + source


def weight_header():
    header = (SOURCE / "weight_view.hpp").read_text()
    header = replace_one(header, '        if (type == "BF16") {',
                         '        if (type == "BF16" || type == "BF16_REPLAY_DOWN") {\n'
                         '            if (type == "BF16_REPLAY_DOWN" && (columns != 1024 || stride != 2048))\n'
                         '                throw std::runtime_error("Invalid canonical Down tensor shape");')
    header = replace_one(header, '            for (size_t r=0;r<rows;++r)\n'
                         '                quantize_bf16(raw.data()+r*columns, values.data()+r*stride, columns);',
                         '            for (size_t r=0;r<rows;++r) {\n'
                         '                quantize_bf16(raw.data()+r*columns, values.data()+r*stride, columns);\n'
                         '                if (type == "BF16_REPLAY_DOWN")\n'
                         '                    std::fill_n(values.data()+r*stride+columns, stride-columns, int64_t{1});\n'
                         '            }')
    header = replace_one(header, '    const int64_t* data() const', '''    Mapping(const std::string& path, size_t count, bool) : values(new int64_t[count]) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input || size_t(input.tellg()) != count * sizeof(int64_t))
            throw std::runtime_error("Incorrect canonical LoRA tensor size: " + path);
        input.seekg(0);
        if (!input.read(reinterpret_cast<char*>(values.data()), count * sizeof(int64_t)))
            throw std::runtime_error("Incomplete canonical LoRA tensor: " + path);
    }
    Mapping(const uint16_t* raw, size_t rows, size_t columns, size_t stride, int64_t padding)
        : values(new int64_t[rows * stride]) {
        for (size_t row = 0; row < rows; ++row) {
            auto* dest = values.data() + row * stride;
            quantize_bf16(raw + row * columns, dest, columns);
            std::fill_n(dest + columns, stride - columns, padding);
        }
    }
    const int64_t* data() const''')
    header = replace_one(header, '    std::vector<int64_t> values;', '    std::unique_ptr<int64_t[]> values;')
    header = replace_one(header, ': values(count, 0)', ': values(new int64_t[count]{})')
    return header.replace('#include <limits>', '#include <limits>\n#include <memory>').replace('values.data()', 'values.get()')


def build(workers=WORKERS):
    with TemporaryDirectory(prefix=".worker-build-", dir=HERE) as scratch:
        stage = Path(scratch)
        shutil.copyfile(SOURCE / "front_w0_batch.cpp", stage / "front_w0_batch.cpp")
        (stage / "apc_batch.cpp").write_text(apc_source())
        (stage / "weight_view.hpp").write_text(weight_header())
        for worker in workers:
            subprocess.run(["/usr/bin/g++", "-O3", "-mavx2", "-std=c++17", "-fopenmp", "-pthread",
                            "-DBOOST_BIND_GLOBAL_PLACEHOLDERS", "-I", str(SOURCE),
                            worker + ".cpp", "-o", worker], check=True, cwd=stage,
                           env={**os.environ, "TMPDIR": scratch})
        for worker in workers:
            os.replace(stage / worker, HERE / "bin" / worker)


if __name__ == "__main__":
    build()
