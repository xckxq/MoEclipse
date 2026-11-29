"""Rebuild the pinned P2 sources into build/ using the bundled SCI source."""

import argparse
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eigen-include", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "build/p2")
    args = parser.parse_args()
    sci = HERE / "vendor/SCI"
    source = HERE / "native/p2"
    build = args.output.resolve()
    libs = build / "sci"
    configure = ["cmake", "-S", str(sci), "-B", str(libs), "-DCMAKE_BUILD_TYPE=Release"]
    eigen_args = []
    if args.eigen_include is not None:
        eigen = args.eigen_include.resolve(strict=True)
        configure.append(f"-DEIGEN_INCLUDE={eigen}")
        eigen_args = ["-isystem", eigen]
    subprocess.run(configure, check=True)
    components = ("Math", "GC", "LinearOT", "BuildingBlocks")
    subprocess.run(["cmake", "--build", libs, "--target",
                    *(f"SCI-{name}" for name in components)], check=True)
    archives = [libs / f"sci_{name.lower()}" / f"libSCI-{name}.a" for name in components]
    subprocess.run(["g++", "-DPRIME_NARROW_TRUNC=1", "-O3", "-std=c++17", "-pthread",
                    "-maes", "-msse4.1", "-mavx", "-mavx2", "-mrdseed", "-faligned-new", "-fopenmp",
                    "-I", source, "-I", sci / "src", "-I", sci, *eigen_args, source / "nonlinear_session.cpp",
                    source / "loopback.cpp", "-Wl,--wrap=bind", "-Wl,--wrap=connect",
                    "-Wl,--start-group", *archives, "-Wl,--end-group",
                    "-lssl", "-lcrypto", "-lgmp", "-o", build / "nonlinear_session"], check=True)


if __name__ == "__main__":
    main()
