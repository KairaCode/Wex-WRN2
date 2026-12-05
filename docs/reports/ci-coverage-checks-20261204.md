# CI coverage checks, 2026-12-04

A dated report (CONTRIBUTING.md rule 6): the local runs behind the CI changes of 2026-12-04 (`cuda-build` job, the CMake build of `libwex`, `actions/setup-go`, the `fuzz_libwex_open` harness, `libwex/**` in the Fuzz workflow). Written on 2026-12-04; the section [Re-run of 2026-12-05](#re-run-of-2026-12-05) was added before the branch was pushed, and the two wall times it corrects are marked. The real GitHub Actions run of these jobs happens only after the branch is pushed; none had run when this was written.

## Machine

One desktop PC, Ryzen 7 9700X (8 cores, 16 threads), 16 GB RAM, GTX 1080 Ti (not used: nothing here runs on a GPU).

- Windows: MSYS2 UCRT64 bash, gcc 16.2.0 (MSYS2 Rev7), Python 3.14.10 (UCRT64); Visual Studio 2022 Build Tools (MSVC 14.44.35207, CMake from Visual Studio); CUDA 12.9 and 13.5.
- WSL2, Ubuntu 24.04: gcc 13.3.0, Ubuntu clang 18.1.3, CMake 3.28.3, CUDA 12.6.85. No Go and no Rust toolchain on either side.

Other jobs of the same machine ran at the same time, so every wall time below is one run under load, not a measurement of speed.

## `scripts/build_cuda_check.sh` (compile only)

| nvcc | Host compiler | Architectures | Sources | Result | Wall time |
|---|---|---|---|---|---|
| 12.9 (Windows) | MSVC 14.44 | sm_61, sm_86, sm_120 | 8 `.cu` files + `make -C libwex cuda` | all compiled, `-Werror all-warnings` | 1 min 30.2 s (not stated to be the final script, see below) |
| 13.5 (Windows) | MSVC 14.44 | sm_86, sm_120 (13.x refuses sm_61) | 8 + `make -C libwex cuda` | all compiled, `-Werror all-warnings` | 1 min 5.5 s (not stated to be the final script, see below) |
| 12.6.85 (WSL2) | gcc 13.3.0 | sm_61, sm_86 (`WEX_CUDA_ARCHS="61 86"`; sm_120 not tried with 12.6) | 6 + `make -C libwex cuda` (the two Windows-only files skipped) | all compiled, `-Werror all-warnings` | 1 min 27.9 s |

`nvcc -c -gencode arch=compute_61,code=sm_61` of a one-line kernel with CUDA 13.5: `nvcc fatal   : Unsupported gpu architecture 'compute_61'`, exit status 1. With CUDA 12.9 every sm_61 compile printed `Support for offline compilation for architectures prior to '<compute/sm/lto>_75' will be removed in a future release`; the script turns that warning off (`-Wno-deprecated-gpu-targets`), since sm_61 is wanted. The first 12.9 attempt failed because MSYS2 rewrote `-Xcompiler=/EHsc` into a path (`C:/msys64/EHsc`); the script passes `-EHsc`. The final script was run again with 12.9 on Windows (all compiled, not timed) and with 12.6 in WSL2 (the time in the table); it was not run again with 13.5 that day. So the 12.9 and 13.5 times of the table are not stated to come from the final script: take them as times of an earlier version, which was not recorded; the committed script's times are in the re-run section. All three rows were compiled against the `c/` folder of `main` at the time, whose recorded sync is `016746f04fd7` (2026-11-28).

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

## Re-run of 2026-12-05

Same machine, same toolchains, other jobs running on it at the same time; each line is one run. The script is the committed `scripts/build_cuda_check.sh` of this branch (the `.cu` list above, unchanged). Windows: MSYS2 bash under the Visual Studio 2022 developer environment (MSVC 14.44.35207).

Why: `python -I check_repo.py --source <KAIRA> --ref origin/master` on this branch reports `mirror FAIL` (41 rows in `sync-map.tsv`, 24 files identical to the application tree at `122ae3773c64`, 24 errors): the `c/` folder of `main` is older than the application tree, and two of the files that differ are compiled by the script (`c/tools/wex_cuda_bridge.cu`, `c/tests/test_wex_nr3_gpu.cu`). This branch changes no `c/` file. The `c/` sync of 2026-12-04 (source commit `122ae3773c64`, made on another branch; `check_repo.py --source` reports `mirror ok` there, 54 rows, 0 errors) was therefore merged into a copy of this branch for these runs only.

| Tree | nvcc | Host compiler | Architectures | Result | Wall time |
|---|---|---|---|---|---|
| this branch (`c/` of `main`) | 12.9.86 (Windows) | MSVC 14.44 | sm_61, sm_86, sm_120 | 8 `.cu` files + `libwex_cuda` compiled, `CUDA build check passed` | 102.2 s |
| this branch (`c/` of `main`) | 13.5.37 (Windows) | MSVC 14.44 | sm_86, sm_120 | 8 + `libwex_cuda` compiled | 84.4 s |
| with the `c/` sync of 2026-12-04 | 12.9.86 (Windows) | MSVC 14.44 | sm_61, sm_86, sm_120 | 8 + `libwex_cuda` compiled | 142.6 s |
| with the `c/` sync of 2026-12-04 | 13.5.37 (Windows) | MSVC 14.44 | sm_86, sm_120 | 8 + `libwex_cuda` compiled | 79.9 s |
| with the `c/` sync and the harness update (below) | 12.6.85 (WSL2) | gcc 13.3.0 | sm_61, sm_86 (`WEX_CUDA_ARCHS="61 86"`) | 6 + `libwex_cuda` compiled, the two Windows-only files skipped | 86.2 s |

In the last tree, the CMake build of `libwex` with gcc 13.3.0 in WSL2 (`cmake -S libwex -B b -DWEX_BUILD_TESTS=ON`, `cmake --build b --config Release --parallel 16`, `ctest`): 2 of 2 tests passed, no line of its log contains `warning`, 3.3 s.

`bash wex4/fuzz/run.sh --replay` on Windows (MSYS2 UCRT64 gcc 16.2.0): this branch passed in 26.1 s, with the `fuzz_libwex_open` line `5 inputs, opened 5 as they are and 5 with the header and index hashes recomputed, 14 and 14 records fetched, 14 different records`. With the `c/` sync alone the replay stopped at the build of `fuzz_q38_wex` after 6.6 s: the synced `c/qwen38_wex.h` uses members `nr4` and `nr4_i4` of `Q38Int4Experts`, which the stand-in `wex4/fuzz/engine/q38_engine.h` of `main` does not have. With the harness update made for that sync on another branch (commit `9fec24c`, "fuzz: build the harnesses against the c/ sync of 2026-12-04") also merged, the replay passed in 31.4 s, with the same `fuzz_libwex_open` line. So `fuzz_q38_wex` needs that update before or with the `c/` sync; this branch does not need it on its own.
