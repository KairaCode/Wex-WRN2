# wnr4/

**WNR4 (codec 8, blob kind 3):** a lossless GPU-parallel record codec (32 rANS lanes per tile decoded by one warp) for MXFP4 (**MX**, kind 0), NVFP4 (**NV**, kind 1), GGUF Q2_0/IQ4_NL slices (**GG**, kind 2), and int4-g64 (**I4**, kind 3) routed-expert records: C99 CPU reference codecs, CUDA decoders (v2), ctypes tool APIs, CUDA helper DLL (ABI 6), and CPU/GPU tests. Specification: [docs/WNR4-SPEC.md](../docs/WNR4-SPEC.md) and [docs/WEX4-SPEC.md](../docs/WEX4-SPEC.md) section 7.3. Whole-model WEX4+WNR4 containers have been built for DeepSeek V4.1 REAP-192 (MX, 122.87 GB, 0.851), Qwen3.8 MXFP4 (MX `G=8` 56.85 GB / 0.885, and compliant `required=0x4` `G=32` `pb=5` byte-exact 56.33 GB / 0.8767), Qwen3.8 INT4-g64 (I4: `G=4` production 53.96 GB, 0.7936; `G=32` archive 53.29 GB, 0.7836; both verified byte-exact), and Qwen3.8 UD-IQ1_M (GG, 33.38 GB, 0.957, verified byte-exact). Engine-side CPU/CUDA decode is integrated in the maintainer's engine tree for kind MX (DeepSeek, helper feature 64) and kind I4 (`qwen38`, helper feature 128, live-verified on RTX 5090); the independent Go (`impl/go-wex4`), Rust (`impl/rust-wex4`), C (`c/wex4.h` + `wex4/wex4_tools.c`), and Python (`wex4/wex4.py`) readers all validate and decode all four WNR4 kinds (MX, NV, GG, I4) across all 159 conformance vectors. What runs today: [STATUS.md](../STATUS.md). Measurements: [docs/BENCHMARKS.md](../docs/BENCHMARKS.md), [docs/reports/wnr4-research-20261121.md](../docs/reports/wnr4-research-20261121.md), [research/wnr4-20261121](../research/wnr4-20261121/README.md) (MX, NV), [research/wnr4-gg-20261121](../research/wnr4-gg-20261121/README.md) (GG), and [research/wnr4-i4-20261122](../research/wnr4-i4-20261122/README.md) (I4).

| File | What it is |
|---|---|
| `wnr4.h` | kinds 0 (MX, MXFP4 slabs) and 1 (NV, NVFP4 slabs): header-only C99 trainer, encoder, reference decoder (`wnr4_decode`) and batch decoder (`wnr4_decode_batch`). For kind MX, `wnr4_decode_tile` decodes the cells of a round with one 32-lane loop per nibble position (CPU path, upstreamed from the engine's vendored copy on 2026-12-04; kind NV keeps the per-cell loop). Before each position it tests whether at least one stream word per active lane is left; if so, no lane checks the word bound at that position. At positions 1 to 27 with CZ off it then runs a loop without the CZ test, and at positions 28 to 31 that loop also needs a round without tail cells; position 0 always tests CZ. `tests/diff_mx_percell.sh` compares it with the per-cell loop it replaced (same error bits, the same bytes for accepted records and the same partial output for refused ones, on valid and randomly mutated records): passed on 2026-12-05, [docs/reports/wnr4-mx-fastpath-diff-20261205.md](../docs/reports/wnr4-mx-fastpath-diff-20261205.md). No speed figure for it is tracked in this repository |
| `wnr4_gg.h` | kind 2 (GG): the 18-byte blocks of the GGUF Q2_0 (ggml type 42) and IQ4_NL (20) slices of a GGUF routed-expert record in WNR4 tiles; every other slice is stored verbatim. Needs `wnr4.h` |
| `wnr4_i4.h` | kind 3 (I4): int4-g64 expert records (1 to 3 matrices of signed int4 codes with one f32 scale per 64 inputs), the scales as indices into the lattice of an FP8 block-scaled source or escaped. Needs `wnr4.h` |
| `wnr4_cuda.cuh` | CUDA decoder of kinds MX and NV: one warp per tile, one launch per batch, output straight into the caller's device destinations |
| `wnr4_gg_cuda.cuh` | CUDA decoder of kind GG, bit-exact with the CPU decoder; the verbatim slices are copied from the record's device copy |
| `wnr4_i4_cuda.cuh` | CUDA decoder of kind I4, bit-exact with the CPU decoder; G <= 64 |
| `tools/wnr4_tools.c` | ctypes API of `wnr4.h`, used by `wex4/wnr4mx.py`, `wex4/test_wnr4mx.py`, and the research scripts |
| `tools/wnr4_gg_tools.c` | ctypes API of `wnr4_gg.h`, used by `wex4/wnr4gg.py` and its tests |
| `tools/wnr4_i4_tools.c` | ctypes API of `wnr4_i4.h`, used by `wex4/wnr4i4.py` and its tests |
| `tools/wnr4_cuda_bridge.cu` | prototype CUDA helper DLL for all four kinds (below) |
| `tests/test_wnr4.c` | CPU tests of MX and NV: `wnr4_prepare`, round trips over G 1..256, partial tiles, ceil form, canonical zero, refusals, a mutation fuzz; the MX fast path over pb 1/5, G 1/7/8/32/64, CZ off/on and ceil masks 0/7/5, with corrupted tiles refused |
| `tests/diff_mx_percell.c`, `tests/diff_mx_percell.sh` | differential check of kind MX: the 32-lane path of `wnr4.h` against the per-cell loop of the `wnr4.h` at main 3cf2450 (the script takes it from git history), on 96 random geometries with valid and mutated records |
| `tests/test_wnr4_gpu.cu` | GPU correctness matrix and L2-flushed RTX 5090 benchmark of MX and NV (`wnr4_cuda.cuh` v2 + ABI-6 bridge: direct launch, job-list, mixed-G fallback, sync/async2, fault isolation, negative cases) |
| `tests/test_wnr4_gg.c` | CPU tests of GG: round trips, refusals, a mutation fuzz, known answers that pin the format bytes |
| `tests/test_wnr4_gg_gpu.cu` | GPU test of GG through the helper on sampled GGUF experts, with kernel-only GB/s |
| `tests/sample_gg_experts.py` | writes the input of the GPU test from a GGUF part |
| `tests/test_wnr4_i4.c` | CPU tests of I4: round trips (planar and pairs, 1 to 3 matrices, hostile scales), refusals, single-bit flips, a mutation fuzz, known answers that pin the format bytes |
| `tests/test_wnr4_i4_gpu.cu` | GPU test of I4 through the helper on sampled int4-g64 records, with kernel-only GB/s |

## Build and test

From the repository root. CPU tests of all four kinds (MSYS2 UCRT64 gcc on Windows; `CC`, `WEX_OPENMP`, `WEX_CFLAGS` and `WEX4_MARCH` as the script's header says):

```
bash scripts/build_wnr4_check.sh          # last line on success: WNR4 CPU check passed
bash wnr4/tests/diff_mx_percell.sh [N]    # MX 32-lane path vs the per-cell loop, N mutations per geometry (default 300); needs git history
```

The same tests by hand, and the three tool libraries (`-march=haswell`, x86-64 only, builds the AVX2 table search of `wnr4.h`; `-static` gives a Windows DLL without MinGW runtime dependencies):

```
gcc -O2 -fopenmp wnr4/tests/test_wnr4.c -o test_wnr4 && ./test_wnr4 [fuzz_iterations]
gcc -O2 -fopenmp wnr4/tests/test_wnr4_gg.c -o test_wnr4_gg && ./test_wnr4_gg [fuzz_iterations]
gcc -O2 -fopenmp wnr4/tests/test_wnr4_i4.c -o test_wnr4_i4 && ./test_wnr4_i4 [fuzz_iterations]
mkdir -p research/wnr4-20261121/out
gcc -O3 -march=haswell -fopenmp -static -shared -o research/wnr4-20261121/out/wnr4_tools.dll wnr4/tools/wnr4_tools.c
gcc -O3 -march=haswell -fopenmp -static -shared -o wnr4_gg_tools.dll wnr4/tools/wnr4_gg_tools.c
gcc -O3 -march=haswell -fopenmp -static -shared -o wnr4_i4_tools.dll wnr4/tools/wnr4_i4_tools.c
```

The helper and the GPU tests of MX/NV, GG, and I4 (CUDA 12.8/13.4; verified across `sm_61` GTX 1080 Ti, `sm_86` RTX 3070, and `sm_120` RTX 5090). On Windows nvcc needs the MSVC host compiler: [research/wnr4-20261121/nvcc.cmd](../research/wnr4-20261121/nvcc.cmd) runs `vcvars64.bat` first. Always pass `-Xcompiler=/O2,/EHsc` on Windows MSVC hosts so host-side record parsing and C++ containers are optimised alongside device code (plain `nvcc -O3` defaults MSVC to `/Od`).

```
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=/O2,/EHsc -shared wnr4/tools/wnr4_cuda_bridge.cu -o wnr4_cuda.dll
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=/O2,/EHsc wnr4/tests/test_wnr4_gpu.cu -o test_wnr4_gpu
./test_wnr4_gpu                           # MX/NV correctness + L2-flushed bench; last line: ALL OK
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=/O2,/EHsc wnr4/tests/test_wnr4_gg_gpu.cu -o test_wnr4_gg_gpu
python -I wnr4/tests/sample_gg_experts.py PART.gguf SAMPLE_DIR 0,6,12,24,36,47 0-15
./test_wnr4_gg_gpu SAMPLE_DIR [G]         # last line on success: all GG checks passed
nvcc -O3 -std=c++17 -arch=sm_120 -Xcompiler=/O2,/EHsc wnr4/tests/test_wnr4_i4_gpu.cu -o test_wnr4_i4_gpu
./test_wnr4_i4_gpu 640x2560,640x2560,2560x640 planar SAMPLE_DIR [G]   # *.rec int4-g64 records; last line: ALL OK
```

The GPU bench and helper test of kinds MX and NV, and the CPU bench, are in the research folder and read packs of real records that `research/wnr4-20261121/measure.py --pack` writes (that folder's README, "Rerun"; `measure.py` loads `wnr4_tools.dll` and `wex_nr3_tools.dll` from `research/wnr4-20261121/out/`, and that README builds the second):

```
nvcc -O3 -std=c++17 -arch=sm_120 -o bench_gpu research/wnr4-20261121/gpu/bench_gpu.cu      # bench_gpu PACK [iterations]
nvcc -O3 -std=c++17 -arch=sm_120 -o test_helper research/wnr4-20261121/gpu/test_helper.cu  # test_helper PACK
gcc -O2 -march=haswell -fopenmp -static -o bench_cpu research/wnr4-20261121/gpu/bench_cpu.c  # bench_cpu PACK [records] [max_threads]
```

## The helper (ABI 6)

`tools/wnr4_cuda_bridge.cu` (ABI 6) is the standalone test and prototype helper of this folder. The engine does not load it: the maintainer's engine tree compiles vendored copies of the three kernels into its own helper (`src/colibri/c/tools/wex_cuda_bridge.cu` there, built from `third_party/wnr4/`, whose `VENDOR.txt` lists a source commit and SHA-256 for each copy; for `wnr4.h` that entry is out of date: it still names the file of main 0631f75, while the vendored copy carries the engine's local 32-lane MX patch, which this folder's `wnr4.h` matches byte for byte since 2026-12-04, checked on 2026-12-05) and advertises them as helper features (`wex_cuda_helper_features()`): `wnr4_cuda.cuh` under feature 64 (`WEX_CUDA_FEATURE_WNR4`, MX and NV models), `wnr4_i4_cuda.cuh` under features 128 (`WEX_CUDA_FEATURE_WNR4_I4`, decode to host) and 1024 (`WEX_CUDA_FEATURE_WNR4_I4_DEV`, decode to device), and `wnr4_gg_cuda.cuh` under feature 512 (`WEX_CUDA_FEATURE_WNR4_GG`). The repository's own production-side helper is `c/tools/wex_cuda_bridge.cu`: since the `c/` sync of 2026-12-04 it is the engine tree's helper, built from the copies in `c/third_party/wnr4/`, and `wex_cuda_helper_features()` returns 2047, all four features included (319 before the sync; [docs/reports/c-mirror-sync-20261204.md](../docs/reports/c-mirror-sync-20261204.md)). `wnr4_cuda_abi()` returns 6 since the I4 entry points were added (5 with the GG entry points, 4 before; the earlier entry points are unchanged). Records come from page-locked host memory and decode straight into caller-owned device memory; a record that fails reports -1 and its destination may hold partial data, so the caller must not use that slot.

| Entry point | Kinds | What it does |
|---|---|---|
| `wnr4_cuda_abi()` | | returns 6 |
| `wnr4_cuda_register_model(blob, bytes, device)` | MX, NV | checks a WNM4 blob and uploads its tables: 0 ok (also when already registered), -1 invalid blob, 1 CUDA error |
| `wnr4_cuda_batch_submit(n, geo, records, totals, owners, model_id, device, dst_scale, dst_weight, stream)` | MX, NV | queues a batch of one geometry; returns a ticket, or -1 bad arguments, -2 model not registered, -3 CUDA or memory error, -4 the slot still holds a batch not waited for |
| `wnr4_cuda_batch_wait(ticket, status)` | all | status per record: 0 decoded, -1 invalid record or failed integrity check, 1 CUDA error; returns the number of records with status != 0, or -1 for an unknown ticket |
| `wnr4_cuda_decode_batch(n, geo, records, totals, owners, model_id, device, dst_scale, dst_weight, status)` | MX, NV | submit and wait in one call |
| `wnr4_cuda_gg_register_model(blob, bytes, device, id)` | GG | as `wnr4_cuda_register_model`, and `*id` = the model id |
| `wnr4_cuda_gg_batch_submit(n, nseg, types, bytes, records, totals, owners, model_id, device, dst, stream)` | GG | one geometry (ggml types and byte sizes of the slices) per batch; each record decodes to its whole slab at `dst[i]`, verbatim slices included; waited for with `wnr4_cuda_batch_wait` |
| `wnr4_cuda_gg_decode_batch(n, nseg, types, bytes, records, totals, owners, model_id, device, dst, status)` | GG | submit and wait in one call |
| `wnr4_cuda_i4_register_model(blob, bytes, device, id)` | I4 | as `wnr4_cuda_gg_register_model` |
| `wnr4_cuda_i4_batch_submit(n, nmat, rows, cols, pairs, records, totals, owners, model_id, device, dst, stream)` | I4 | one geometry per batch; each record decodes to its whole bytes at `dst[i]` (4-byte aligned); a record of G above 64 gets -1 (decode it on the CPU); waited for with `wnr4_cuda_batch_wait` |
| `wnr4_cuda_i4_decode_batch(n, nmat, rows, cols, pairs, records, totals, owners, model_id, device, dst, status)` | I4 | submit and wait in one call |
| `wnr4_cuda_release_thread()` | all | frees this thread's slots on every device, after waiting for batches in flight |

Up to 4 batches may be in flight per calling thread and device; a fifth submit before a wait gets -4, so no verdict is dropped. Every ticket is waited for on the thread that submitted it, and the record buffers stay unchanged until then. With `stream` NULL the helper uses its own non-blocking streams, which are not ordered after work on the legacy default stream. Every call leaves the caller's current CUDA device as it found it. The file's comments give the arguments in full.

## Packing and verifying

- **Kind GG:** `wex4/gguf2wex4.py pack RAW.wex4 MODEL.gguf` writes a RAW container (with `--experts-only`, of the routed experts alone); `wex4/wnr4gg.py` then trains a model (`train RAW.wex4 MODEL.wnm4 --dll D [--every K]`), packs a codec-8 container (`pack RAW.wex4 OUT.wex4 --model MODEL.wnm4 --dll D`, G = 32 unless `--G` says otherwise), decodes and compares every record (`verify OUT.wex4 --source RAW.wex4 --dll D`) and rebuilds the GGUF parts from a container that is not experts-only (`unpack`). D is `wnr4_gg_tools.dll` from above. Tests: `python -I wex4/test_wnr4gg.py`, which builds the library itself with `$CC`. See [wex4/README.md](../wex4/README.md).
- **Kind I4:** `wex4/wnr4i4.py` takes any RAW WEX4 container whose int4-g64 expert records hold 1 to 3 U8 code tensors `[rows, cols / 2]` followed by their F32 scale tensors `[rows, cols / 64]`: `train RAW.wex4 MODEL.wnm4 --dll D [--every K]`, `pack RAW.wex4 OUT.wex4 --model MODEL.wnm4 --dll D [--G 32] [--pairs]`, `verify OUT.wex4 --source RAW.wex4 --dll D`. D is `wnr4_i4_tools.dll` from above. Tests: `python -I wex4/test_wnr4i4.py`, which builds the library itself with `$CC`.
- **Kinds MX and NV:** `wex4/wnr4mx.py` trains (`train RAW.wex4 MODEL.wnm4 --dll D [--every K] [--pb 1|5] [--cz]`), packs (`pack RAW.wex4 OUT.wex4 --model MODEL.wnm4 --dll D [--G 32] [--cz]`), and verifies (`verify OUT.wex4 [--source RAW.wex4] --dll D`) MXFP4 and NVFP4 WEX4+WNR4 EXPERT containers (setting `required_features` bit 2 `WNR4_EXPERT = 0x4`). Tests: `python -I wex4/test_wnr4mx.py` (run by `scripts/check_all.sh`). `research/wnr4-20261121/measure.py` also trains/measures held-out records and `--pack` writes records for the earlier GPU/CPU benches.

## Not in CI

`scripts/check_all.sh`, which CI runs, runs `scripts/build_wnr4_check.sh`, `wex4/test_wnr4gg.py`, `wex4/test_wnr4i4.py`, and `wex4/test_wnr4mx.py`. Nothing that needs a GPU is in CI: the helper, `tests/test_wnr4_gpu.cu`, `tests/test_wnr4_gg_gpu.cu`, `tests/test_wnr4_i4_gpu.cu`, and the benches of `research/wnr4-20261121/gpu/`; nor is any run on a real model. The MX/NV v2 CUDA decoder has been verified on `sm_61` (GTX 1080 Ti, Pascal fallback), `sm_86` (RTX 3070, Ampere `cp.async`), and `sm_120` (RTX 5090, Blackwell).
