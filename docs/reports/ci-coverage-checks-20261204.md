# CI coverage checks, 2026-12-04

A dated report (CONTRIBUTING.md rule 6): the local runs behind the CI changes of 2026-12-04 (`cuda-build` job, the CMake build of `libwex`, `actions/setup-go`, the `fuzz_libwex_open` harness, `libwex/**` in the Fuzz workflow). Not edited afterwards. The real GitHub Actions run of these jobs happens only after the branch is pushed; none had run when this was written.

## Machine

One desktop PC, Ryzen 7 9700X (8 cores, 16 threads), 16 GB RAM, GTX 1080 Ti (not used: nothing here runs on a GPU).

- Windows: MSYS2 UCRT64 bash, gcc 16.2.0 (MSYS2 Rev7), Python 3.14.10 (UCRT64); Visual Studio 2022 Build Tools (MSVC 14.44.35207, CMake from Visual Studio); CUDA 12.9 and 13.5.
- WSL2, Ubuntu 24.04: gcc 13.3.0, Ubuntu clang 18.1.3, CMake 3.28.3, CUDA 12.6.85. No Go and no Rust toolchain on either side.

Other jobs of the same machine ran at the same time, so every wall time below is one run under load, not a measurement of speed.

## `scripts/build_cuda_check.sh` (compile only)

| nvcc | Host compiler | Architectures | Sources | Result | Wall time |
|---|---|---|---|---|---|
| 12.9 (Windows) | MSVC 14.44 | sm_61, sm_86, sm_120 | 8 `.cu` files + `make -C libwex cuda` | all compiled, `-Werror all-warnings` | 1 min 30.2 s |
| 13.5 (Windows) | MSVC 14.44 | sm_86, sm_120 (13.x refuses sm_61) | 8 + `make -C libwex cuda` | all compiled, `-Werror all-warnings` | 1 min 5.5 s |
| 12.6.85 (WSL2) | gcc 13.3.0 | sm_61, sm_86 (`WEX_CUDA_ARCHS="61 86"`; sm_120 not tried with 12.6) | 6 + `make -C libwex cuda` (the two Windows-only files skipped) | all compiled, `-Werror all-warnings` | 1 min 27.9 s |

`nvcc -c -gencode arch=compute_61,code=sm_61` of a one-line kernel with CUDA 13.5: `nvcc fatal   : Unsupported gpu architecture 'compute_61'`, exit status 1. With CUDA 12.9 every sm_61 compile printed `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed in a future release`; the script turns that warning off (`-Wno-deprecated-gpu-targets`), since sm_61 is wanted. The first 12.9 attempt failed because MSYS2 rewrote `-Xcompiler=/EHsc` into a path (`C:/msys64/EHsc`); the script passes `-EHsc`. The final script was run again with 12.9 on Windows (all compiled) and with 12.6 in WSL2 (the time in the table).

Not run: the CI container itself (`nvidia/cuda:12.9.1-devel-ubuntu24.04`, about 5.7 GB of compressed layers for amd64, was not pulled; its tag and index digest `sha256:020bc241a628776338f4d4053fed4c38f6f7f3d7eb5919fecb8de313bb8ba47c` were checked with `docker manifest inspect` and the registry API). Nothing was run on a GPU.

## `libwex` through CMake

| Where | Compiler | Commands | Result | Wall time |
|---|---|---|---|---|
| Windows | MSVC 14.44 (Visual Studio 17 2022 generator) | `cmake -S libwex -B b -DWEX_BUILD_TESTS=ON`, `cmake --build b --config Release`, `ctest --test-dir b -C Release` | 2 of 2 tests passed (`test_libwex_io`, `test_libwex_c`); MSVC warnings not checked | 4.8 s |
| WSL2 | gcc 13.3.0 | the same | 2 of 2 tests passed, no compiler warning | 14.4 s |

## Fuzzing (`wex4/fuzz/run.sh`)

WSL2, Ubuntu clang 18.1.3, `-fsanitize=fuzzer,address,undefined`, `bash wex4/fuzz/run.sh 60`: 7 harnesses in 8 runs of 60 s each, in waves of 4, from an empty corpus; total wall time 2 min 35.8 s; exit status 0, no crash, no sanitizer report, no failed oracle. One run. From its log:

| Run | Inputs | `cov` / `ft` | Peak RSS (MB) |
|---|---|---|---|
| `fuzz_wex4_file` | 34,886 | 933 / 3,254 | 511 |
| `fuzz_wnr3_record` | 5,525 | 288 / 927 | 359 |
| `fuzz_wex4_verify` | 7,573 | 328 / 729 | 258 |
| `fuzz_store_wex` | 2,277 | 740 / 1,630 | 239 |
| `fuzz_store_wex-legacy` | 2,075 | 628 / 1,407 | 336 |
| `fuzz_q38_wex` | 2,801 | 1,013 / 2,618 | 420 |
| `fuzz_wnr3_cuda` | 207 | 7,029 / 23,959 | 761 |
| `fuzz_libwex_open` | 2,002 | 887 / 2,241 | 464 |

Exit line of `fuzz_libwex_open`: `2002 inputs, opened 44 as they are and 95 with the header and index hashes recomputed, 71 and 105 records fetched, 23 different records`.

libFuzzer cuts a seed to `-max_len`: `fuzz_wex4_file -runs=0` on `valid/wnr4-nv-pb1.wex4` (6,590,464 bytes) alone accepted it 0 times with `-max_len=1048576` (the value `run.sh` gives the file harnesses) and once with `-max_len=8388608` (the value it gives `fuzz_libwex_open`).

Replays (no fuzzing engine): `bash wex4/fuzz/run.sh --replay` with gcc 13.3.0 in WSL2 passed in 54.2 s (`fuzz_libwex_open`: 5 inputs replayed, each opened both ways, 14 and 14 records fetched); on Windows with MSYS2 UCRT64 gcc 16.2.0 (`libwex/src/wex_io_win.c`) it passed in 36.6 s, with the same `fuzz_libwex_open` line. `fuzz_libwex_open` built with clang 18.1.3 and `-fsanitize=thread`, and with `-fsanitize=memory`, replayed its 5 seeds with no report; with MemorySanitizer the harness skips every input, and a copy built without that skip also ran clean, `libwex` reading through `linux-pread` there (`io_uring` not taken under WSL2).

## `scripts/check_all.sh`

`bash scripts/check_all.sh` on Windows, MSYS2 UCRT64 gcc 16.2.0 and Python 3.14.10, 16 logical CPUs, the parallel default (no `WEX_NO_PARALLEL`), in a fresh git checkout of this change: last line `all checks passed`, 89.4 s of wall time, one run, other jobs running on the machine. Not timed: Linux, macOS, `WEX_NO_PARALLEL=1`.
