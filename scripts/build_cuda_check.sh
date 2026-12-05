#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
# Compile-only check of the maintained CUDA sources listed below (not the .cu files of archive/, research/, bench/
# or integration/): nothing is run, no GPU is needed, only nvcc and its
# host compiler (on Windows MSVC: run it from a Visual Studio developer shell, with MSYS2 or Git Bash on PATH).
# Each source is compiled with `nvcc --threads 0` and one -gencode for every architecture of WEX_CUDA_ARCHS
# (default 61 86 120; with nvcc 13 or newer 86 120, because CUDA 13 no longer builds sm_61):
#   wnr4/tools/wnr4_cuda_bridge.cu, wnr4/tests/test_wnr4_gpu.cu, wnr4/tests/test_wnr4_i4_gpu.cu,
#   wnr4/tests/test_wnr4_gg_gpu.cu, c/tools/wex_cuda_bridge.cu, libwex/tests/test_libwex_gpu.cu (each to an object
#   file), the libwex CUDA backend (make -C libwex cuda, linked as a shared library), and on Windows only
#   c/tests/test_wex_nr3_gpu.cu and c/tools/bench_wex_cuda.cu, which include windows.h (elsewhere they are listed
#   as skipped).
# NVCC names nvcc (default: nvcc on PATH). WEX_NO_PARALLEL=1 compiles one source at a time; by default all of them
# run at once. Output goes to out/cuda-check/ (git-ignored).
# Usage: bash scripts/build_cuda_check.sh     (last line on success: CUDA build check passed)
set -eu
cd "$(dirname "$0")/.."
NVCC=${NVCC:-nvcc}
O=out/cuda-check
rm -rf "$O"
mkdir -p "$O/logs"
"$NVCC" --version | tail -n 2
major=$("$NVCC" --version | sed -n 's/.*release \([0-9][0-9]*\)\..*/\1/p')
if [ -z "${WEX_CUDA_ARCHS-}" ]; then
  if [ "${major:-0}" -ge 13 ]; then WEX_CUDA_ARCHS="86 120"; else WEX_CUDA_ARCHS="61 86 120"; fi
fi
GENCODE=""
for a in $WEX_CUDA_ARCHS; do GENCODE="$GENCODE -gencode arch=compute_$a,code=sm_$a"; done
echo "architectures: $WEX_CUDA_ARCHS"
# the flags of every call; the libwex Makefile adds its own -O2 -std=c++17. sm_61 is wanted (GTX 10xx), so the
# warning of CUDA 12.x that architectures before sm_75 will be removed is turned off
COMMON="--threads 0 -Werror all-warnings -Wno-deprecated-gpu-targets$GENCODE"
SRCS="wnr4/tools/wnr4_cuda_bridge.cu wnr4/tests/test_wnr4_gpu.cu wnr4/tests/test_wnr4_i4_gpu.cu
wnr4/tests/test_wnr4_gg_gpu.cu c/tools/wex_cuda_bridge.cu libwex/tests/test_libwex_gpu.cu"
case $(uname -s) in
  MINGW*|MSYS*|CYGWIN*)
    COMMON="$COMMON -Xcompiler=-EHsc"   # -EHsc, not /EHsc: MSYS2 would turn /EHsc into a path
    SRCS="$SRCS c/tests/test_wex_nr3_gpu.cu c/tools/bench_wex_cuda.cu" ;;
  *) echo "skipped (they include windows.h): c/tests/test_wex_nr3_gpu.cu c/tools/bench_wex_cuda.cu" ;;
esac

# one job: a name, then the command; its output goes to $O/logs/NAME.log
names=() pids=()
job() {
  local name=$1
  shift
  if [ -n "${WEX_NO_PARALLEL-}" ]; then
    s=0; "$@" > "$O/logs/$name.log" 2>&1 || s=$?
    names+=("$name"); pids+=("$s")
  else
    "$@" > "$O/logs/$name.log" 2>&1 &
    names+=("$name"); pids+=($!)
  fi
}
for src in $SRCS; do
  n=$(basename "$src" .cu)
  # shellcheck disable=SC2086
  job "$n" "$NVCC" -O2 -std=c++17 $COMMON -c "$src" -o "$O/$n.o"
done
# the libwex backend through its own Makefile, into out/cuda-check/libwex (OUT is relative to libwex/)
job libwex_cuda make -C libwex cuda NVCC="$NVCC" OUT=../$O/libwex NVCCFLAGS="$COMMON"

rc=0
for i in "${!names[@]}"; do
  if [ -n "${WEX_NO_PARALLEL-}" ]; then s=${pids[$i]}; else s=0; wait "${pids[$i]}" || s=$?; fi
  if [ "$s" = 0 ]; then echo "compiled: ${names[$i]}"; else echo "FAILED: ${names[$i]}"; rc=1; fi
  if [ -s "$O/logs/${names[$i]}.log" ]; then sed 's/^/  /' "$O/logs/${names[$i]}.log"; fi
done
[ "$rc" = 0 ] || exit 1
echo "CUDA build check passed"
