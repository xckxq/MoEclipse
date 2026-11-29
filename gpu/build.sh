#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
SEAL_SOURCE=${SEAL_SOURCE:-$PWD/dependencies/seal}
SEAL_BUILD=${SEAL_BUILD:-$PWD/dependencies/seal-build}
TROY_SOURCE=${TROY_SOURCE:-$PWD/dependencies/troy}
TROY_LIB=${TROY_LIB:-$PWD/bin/troy/src/libtroy.so}
BICYCL_SOURCE=${BICYCL_SOURCE:-$PWD/dependencies/bicycl}
CGBN_SOURCE=${CGBN_SOURCE:-$PWD/dependencies/cgbn}

out=$(realpath -m -- "${BUILD_DIR:-$PWD/build}")
mkdir -p "$out/tmp" "$out/troy/src"
export TMPDIR="$out/tmp"
cuda="$CUDA_HOME/targets/x86_64-linux"
nvcc="$CUDA_HOME/bin/nvcc"
if [[ ! -x "$nvcc" || ! -f "$cuda/lib/libcudart.so.12" ]]; then
    printf 'CUDA Toolkit 12.4 not found at %s\n' "$CUDA_HOME" >&2
    exit 2
fi
compiler=${CXX:-g++}
seal_lib="$SEAL_BUILD/lib/libseal-4.1.a"
cpu=(-O3 -DNDEBUG -std=c++17 -pthread -I"$SEAL_SOURCE/native/src" -I"$SEAL_BUILD/native/src")
cuda_link=(-L"$cuda/lib" -lcudart "-Wl,-rpath,$cuda/lib")
troy=(-DTROY_MEMORY_POOL -DTROY_DEVICE_SYNCHRONIZE_ON_MULTIPLE_THREAD -I"$TROY_SOURCE/src")
encode=(-DMOECLIPSE_BFV_DIRECT_SCATTER -DMOECLIPSE_BFV_RESIDENT_LIFT -DMOECLIPSE_BFV_DIAGONAL_MAJOR
    -DMOECLIPSE_BFV_PARALLEL_LIFT -DMOECLIPSE_BFV_FUSED_LIFT_NTT -DMOECLIPSE_BFV_FUSED_PACK_INTT
    -DMOECLIPSE_BFV_HALF_DIAGONALS -DMOECLIPSE_BFV_MIRROR_PREENCODE)

cp -L -- "$TROY_LIB" "$out/troy/src/libtroy.so"
"$nvcc" -O3 -std=c++17 -arch=sm_89 "${troy[@]}" "${encode[@]}" -c src/bfv_slots.cu -o "$out/bfv_slots.o"
"$nvcc" -O3 -std=c++17 -arch=sm_89 "${troy[@]}" -DMOECLIPSE_BFV_HALF_DIAGONALS \
    -c src/bfv_accumulate.cu -o "$out/bfv_accumulate.o"
"$nvcc" -O3 -std=c++17 -arch=sm_89 "${troy[@]}" -DMOECLIPSE_BFV_FUSED_SWITCH_MAC \
    -c src/bfv_rotate.cu -o "$out/bfv_rotate.o"
"$compiler" "${cpu[@]}" workers/bfv_edge_stage4.cpp "$seal_lib" -o "$out/bfv_edge_stage4"
"$compiler" "${cpu[@]}" "${troy[@]}" "${encode[@]}" -DMOECLIPSE_BFV_DIRECT -DMOECLIPSE_BFV_FUSED_ACCUMULATE \
    -DMOECLIPSE_BFV_FUSED_ROTATE -Isrc -I"$cuda/include" workers/bfv_cloud_stage4.cpp \
    "$out/bfv_slots.o" "$out/bfv_accumulate.o" "$out/bfv_rotate.o" "$seal_lib" -L"$out/troy/src" \
    -ltroy '-Wl,-rpath,$ORIGIN/troy/src' "${cuda_link[@]}" -o "$out/bfv_cloud_stage4"
"$compiler" -O3 -std=c++17 -shared -fPIC src/bfv_reference.cpp -o "$out/bfv_reference.so"

jl=(-Isecure_include -Isrc -I"$BICYCL_SOURCE/src")
jl_cuda=(-std=c++17 -O3 -arch=sm_89 -Xcompiler=-fopenmp "${jl[@]}" -I"$CGBN_SOURCE/include")
"$nvcc" "${jl_cuda[@]}" -DMOECLIPSE_JL_PUBLIC_WIDTH=16 -DMOECLIPSE_JL_RECOVERY_WIDTH=16 \
    -c src/jl_batch_cuda.cu -o "$out/jl_batch_cuda.o"
"$nvcc" "${jl_cuda[@]}" -DMOECLIPSE_JL_CUDA_LIBRARY -DMOECLIPSE_JL_GLOBAL_WINDOW -DMOECLIPSE_JL_CUDA_ENCRYPT \
    -c src/jl_gpu_probe.cu -o "$out/jl_secure_offload.o"
for role in cloud edge; do
    "$compiler" -O2 -DNDEBUG -std=c++17 -fopenmp "${jl[@]}" "workers/jl_stage4_$role.cpp" \
        "$out/jl_batch_cuda.o" "$out/jl_secure_offload.o" -lgmpxx -lgmp "${cuda_link[@]}" -o "$out/jl_stage4_$role"
done
