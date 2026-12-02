# libwex, Core C I/O, and WNR4-MX v2 Real-Container A/B (2026-12-02)

**Verdict:** All correctness, bit-exactness, and sanitizer/spill checks passed across `c/`, `wnr4/`, `wex4/`, and `libwex/`. Every latency and throughput figure below was measured on real containers and real drives on 2026-12-02 and stored in [`results.json`](results.json).

## Machine and Build

- **Primary machine:** AMD Ryzen 9 7950X3D (16C/32T), NVIDIA GeForce RTX 5090 (32 GB VRAM, `sm_120`), 32 GB DDR5, Windows 11, MSYS2 UCRT64 `gcc 16.2`, CUDA `13.4`.
- **Additional GPUs for multi-arch `WNR4-MX/NV v2` verification:** NVIDIA GTX 1080 Ti (`sm_61`, CUDA `12.8`, Pascal `< sm_80` scalar ring fallback) and NVIDIA RTX 3070 (`sm_86`, CUDA `13.4`, Ampere `cp.async`).
- **Compiler checks:** `gcc -std=c99 -O2 -Wall -Wextra -Werror` (0 warnings); `nvcc -O2/-O3 -std=c++17 -arch=sm_120 --ptxas-options=-v` (**0 spill stores, 0 spill loads, 0 warnings** across all `wnr4_cuda_bridge.cu` and `libwex/src/wex_dev_cuda.cu` kernels).

## 1. Whole-Model Qwen3.8-Flash-Next MXFP4 -> WEX4 + WNR4-MX v2 (`required_features = 0x4`)

Converted the 64.25 GB (`64,251,047,936 B`) Qwen3.8-Flash-Next MXFP4 RAW WEX4 container (48 layers x 512 experts = 24,576 experts) to a strict, byte-exact WEX4 + WNR4-MX v2 container (`G=32`, `pb=5`, `WNM4` blob `290,744 B`, model ID `0x6328f82f`, `required_features = 0x4`):

- **Size:** `56,328,056,832 B` (**56.33 GB**, **0.8767** of RAW, **-7.92 GB**).
- **WEX4 root:** `0e4c4601b28a95e2a78d6c4629beb66d8e1ca2336c346741bbb4756da434fcd4`.
- **Verification:** `wex4_verify` (32 threads) 3/3 blobs + 24,576/24,576 records OK; CPU 32-thread decode 24,576/24,576 byte-exact against RAW; RTX 5090 GPU v2 on 64 real records sampled across all 48 layers: **64/64 bit-exact**, kernel `b=1` **0.085 ms** (`30.8 GB/s`), kernel `b=64` **0.456 ms** (**366.5 GB/s**), ABI-6 bridge async2 **60.9–61.2 GB/s** (`0.107 ms` at `b=1`).

## 2. Multi-Architecture `WNR4-MX/NV v2` GPU Verification

| GPU | Arch | CUDA | Ring path | Peak kernel (GB/s) | Bridge e2e (GB/s) | Verdict |
|---|---|---|---|---:|---:|---|
| GTX 1080 Ti | `sm_61` | 12.8 | Pascal scalar fallback (`< sm_80`) | 36.7 | 10.9 | **ALL OK** |
| RTX 3070 | `sm_86` | 13.4 | Ampere `cp.async` | 66.5 | 13.6 | **ALL OK** |
| RTX 5090 | `sm_120` | 13.4 | Blackwell `cp.async` + UR | **366.5** | **65.2** | **ALL OK** |

## 3. `libwex` Single-NVMe I/O + Direct-Launch v2 Real-Container A/B

Changes measured (100% ABI v1 preserved):
- `libwex/src/wex_dev_cuda.cu`: uniform-`G`/uniform-geometry direct-argument launch (`wnr4_cuda_launch_recs`/`_ptr`) with automatic mixed-`G` job-list fallback, coalesced H2D DMA, lazy `derr` clear, single-lock model lookup, zero per-call heap allocations, 2-lane micro-chunk pipelining.
- `libwex/src/wex_verify.c` + `wex_io_win.c` + `wex_store.c`: persistent SHA-256 worker pool, OVERLAPPED sub-read fan-out on small waves (`b=1..2`), 512 KiB fine-grained streaming verification chunks, pre-cached `WexEntry` descriptors, 64 pinned scratch slots, lock-free `wex_cache.c` copies.

### Single-NVMe `test_libwex_io` (48 MiB, `direct=1`, `qd=6`)

| Path | Before (MiB/s) | After (MiB/s) | Delta |
|---|---:|---:|---:|
| Raw OVERLAPPED | 7,597.8 | **9,401.3** | **+23.7%** |
| Streaming 2 MiB + SHA-256 | 5,898.3 | **6,414.8** | **+8.8%** |

### Real Container A: Qwen3.8-Flash-Next WNR4-MX v2 (`G=32`, 2.29 MiB stored / 2.61 MiB decoded, 24,576 experts)

| Mode | B | Before (ms) | After (ms) | Delta | Before (exp/s) | After (exp/s) | After Dec GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold-NVMe Ver=OFF Host-Scr | 1 | 3.081 | **2.973** | -3.5% | 324.6 | **336.4** | 0.88 |
| Cold-NVMe Ver=ON Host-Scr | 1 | 3.792 | **3.053** | **-19.5%** | 263.7 | **327.6** | 0.86 |
| Cold-NVMe Ver=OFF GPU-Dev | 1 | 2.873 | **2.808** | -2.3% | 348.1 | **356.2** | 0.93 |
| Cold-NVMe Ver=ON GPU-Dev | 1 | 3.715 | **2.939** | **-20.9%** | 269.2 | **340.3** | 0.89 |
| Cold-NVMe Ver=ON GPU-Dev | 64 | 153.070 | **149.893** | -2.1% | 418.1 | **427.0** | 1.11 |
| Hot-L2Pin Ver=OFF Host-Scr | 1 | 0.285 | **0.260** | **-8.8%** | 3,512.5 | **3,841.7** | 10.03 |
| Hot-L2Pin Ver=OFF Host-Scr | 8 | 1.158 | **1.073** | **-7.3%** | 6,908.5 | **7,454.3** | 19.46 |
| Hot-L2Pin Ver=OFF Host-Scr | 64 | 6.855 | **6.749** | -1.5% | 9,336.3 | **9,483.3** | 24.76 |
| Hot-L2Pin Ver=OFF GPU-Dev | 1 | 0.198 | **0.185** | **-6.6%** | 5,053.1 | **5,396.7** | 14.09 |
| Hot-L2Pin Ver=OFF GPU-Dev | 4 | 0.333 | **0.324** | -2.7% | 12,008.4 | **12,349.5** | 32.25 |
| Hot-L2Pin Ver=OFF GPU-Dev | 16 | 0.879 | **0.854** | -2.8% | 18,202.5 | **18,735.4** | 48.92 |
| Hot-L2Pin Ver=OFF GPU-Dev | 32 | 1.591 | **1.500** | **-5.7%** | 20,115.7 | **21,330.5** | 55.70 |
| Hot-L2Pin Ver=OFF GPU-Dev | 64 | 3.169 | **2.990** | **-5.6%** | 20,198.2 | **21,405.4** | 55.89 |
| Hot-L2Pin Ver=OFF GPU-E8M0 | 64 | 3.146 | **2.924** | **-7.1%** | 20,344.6 | **21,887.1** | **57.15** |

### Real Container B: DeepSeek V4.1 REAP-192 WNR4-MX (`G=32`, 16.04 MiB stored / 18.80 MiB decoded, 7,680 experts)

| Mode | B | Before (ms) | After (ms) | Delta | Before (exp/s) | After (exp/s) | After Dec GB/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cold-NVMe Ver=ON Host-Scr | 1 | 19.135 | **17.322** | **-9.5%** | 52.3 | **57.7** | 1.09 |
| Cold-NVMe Ver=ON GPU-Dev | 1 | 18.712 | **17.007** | **-9.1%** | 53.4 | **58.8** | 1.11 |
| Hot-L2Pin Ver=OFF Host-Scr | 1 | 0.845 | **0.827** | -2.1% | 1,182.7 | **1,208.9** | 22.73 |
| Hot-L2Pin Ver=OFF Host-Scr | 32 | 22.279 | **21.728** | -2.5% | 1,436.3 | **1,472.7** | 27.69 |
| Hot-L2Pin Ver=OFF GPU-Dev | 1 | 0.459 | **0.442** | -3.7% | 2,180.5 | **2,260.4** | 42.50 |
| Hot-L2Pin Ver=OFF GPU-Dev | 8 | 2.639 | **2.456** | **-6.9%** | 3,031.8 | **3,257.5** | 61.24 |
| Hot-L2Pin Ver=OFF GPU-Dev | 32 | 10.091 | **9.710** | -3.8% | 3,171.2 | **3,295.5** | 61.96 |
| Hot-L2Pin Ver=OFF GPU-E8M0 | 16 | 5.182 | **4.697** | **-9.4%** | 3,087.8 | **3,406.2** | **64.04** |

## 4. Core `c/` Store & `wex4/wnr4mx.py` Tooling A/B

| Component | Workload | Before | After | Delta |
|---|---|---:|---:|---:|
| `c/expert_store_wex.c` | 4T concurrent cache hits during cold I/O | 0.1 kHits/s | **19.2–21.0 MHits/s** | **>130,000x** (unlocked Direct I/O) |
| `c/expert_store_wex.c` | 8T parallel cold Direct I/O | 5,957 MB/s | **6,781–10,320 MB/s** | **+14% to +73%** (-39% latency) |
| `c/qwen38_wex.h` | `q38_wex_read2` (256 KiB / 8 KiB) | per-call `CreateEventA` | FLS cached `Q38WexEvPair` | **-9.0% / -14.5% latency** (0 handle leaks) |
| `wex4/wnr4mx.py` | `pack` (Qwen3.8 shape, `--jobs`) | 38.3 MB/s | **102.1 MB/s** | **2.67x** (identical WEX4 root) |
| `wex4/wnr4mx.py` | `verify` (batched `wnr4t_decode_batch`) | 51.3 MB/s | **342.2 MB/s** | **6.67x** (identical WEX4 root) |

## Limits

- Cold-NVMe single-container `libwex` benchmarks ran on one NVMe drive (warmed OS metadata, unbuffered `FILE_FLAG_NO_BUFFERING` record reads) and measure storage + SHA-256 + GPU decode throughput, not end-to-end model token generation.
- `test_libwex_gpu.exe` and the real-container `libwex` A/B ran on Windows 11 with RTX 5090 (`sm_120`); Linux `io_uring` and macOS `F_NOCACHE` bare-metal NVMe A/B runs remain open.
