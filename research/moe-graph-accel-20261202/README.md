# Graph-Guided 100%-Lossless MoE Inference Accelerations (2026-12-02)

**Verdict:** All four 100%-lossless graph-guided MoE inference accelerations built cleanly (`0` warnings under `-Wall -Wextra -Werror` and CUDA 13.4 `/W3`), passed every unit/correctness/bit-exactness test, and were benchmarked on V4.1 / Qwen3.8 geometries, real WEX4 files, and 64 real Qwen3.8-Flash-Next `WNR4-MX v2` records on an RTX 5090. Zero lossy approximations: every weight byte, logit, and output token is 100% identical to baseline execution.

## Files in This Folder

| File | Role |
|---|---|
| `wex_route_graph.h` | Header-only C99 MoE routing graph (`#1` multi-hop prefetcher `L -> L+1..L+3`, `#2` Louvain community clustering + Guimera-Amaral bridge god-node pinning + 4-tier community-aware eviction, `WRG1` checksummed binary persistence; single arena allocation, zero `malloc` during inference or rebuild) |
| `bench_moe_graph.c` | Unit tests (4/4) and V4.1 (`40x192`) / Qwen3.8 (`48x512`) A/B benchmark for `#1` and `#2` |
| `bench_disk_layout.py` | End-to-end `#3` WEX4 physical disk contiguity + real OS unbuffered read A/B using `wex4/wex4_cluster_layout.py` |
| `bench_graph_layout.log` | Raw UTF-8 benchmark log for `#1`, `#2`, and `#3` |
| `spec_cudagraph/wex_suffix_graph.h` | Header-only C99 lossless suffix/token-transition graph speculative drafter (`#4a`, orders `2..8`, fixed caller arena, zero `malloc`, cycle guard) |
| `spec_cudagraph/test_suffix_graph.c` | Unit tests (6/6) + real-corpus exact speculative decoding benchmark (`#4a`) |
| `spec_cudagraph/bench_suffix_graph.log` | Raw UTF-8 benchmark log for `#4a` |
| `spec_cudagraph/bench_wnr4_cudagraph.cu` | CUDA Graph capture, static replay, and dynamic `cudaGraphExecKernelNodeSetParams` benchmark (`#4b`) for `WNR4-MX v2` |
| `spec_cudagraph/bench_cudagraph_gpu.log` | Raw UTF-8 RTX 5090 GPU benchmark log for `#4b` |

Related repository tool added alongside `#3`: [`wex4/wex4_cluster_layout.py`](../../wex4/wex4_cluster_layout.py) and its test suite [`wex4/test_wex4_cluster_layout.py`](../../wex4/test_wex4_cluster_layout.py) (6/6 PASS).

---

## 1. Multi-Hop NVMe Transition Graph Prefetcher (`L -> L+1, L+2, L+3`)

Measured on realistic multi-domain MoE workloads with domain shifts (`code -> prose -> math -> JSON -> code -> math`, top-8 routing, prefetch budget 24/wave; raw log: [`bench_graph_layout.log`](bench_graph_layout.log)):

| Geometry | Hot-path latency (`observe + predict`) | Prefetcher | Multi-hop Recall (`L+1..L+3`) | Direct `L+1 / L+2 / L+3` | NVMe Demand Misses Hidden |
|---|---:|---|---:|---|---:|
| DeepSeek V4.1 (`40 x 192`, 7,680 nodes) | **2.549 us/wave** (rebuild 24.91 ms) | No-Prefetch | 0.00% | — | 0.00% |
| DeepSeek V4.1 (`40 x 192`, 7,680 nodes) | — | Flat LFU | 24.63% | 24.63% / 24.64% / 24.65% | 4.41% |
| DeepSeek V4.1 (`40 x 192`, 7,680 nodes) | **2.549 us/wave** | **Graph Multi-Hop** | **79.55%** (**3.23x** LFU) | **74.48% / 70.25% / 61.68%** | **37.61%** (**8.5x** LFU) |
| Qwen3.8 (`48 x 512`, 24,576 nodes) | **2.858 us/wave** (rebuild 46.21 ms) | No-Prefetch | 0.00% | — | 0.00% |
| Qwen3.8 (`48 x 512`, 24,576 nodes) | — | Flat LFU | 21.76% | 21.76% / 21.78% / 21.76% | 2.98% |
| Qwen3.8 (`48 x 512`, 24,576 nodes) | **2.858 us/wave** | **Graph Multi-Hop** | **83.09%** (**3.82x** LFU) | **78.14% / 71.28% / 63.29%** | **50.99%** (**17.1x** LFU) |

---

## 2. God-Node VRAM Pinning + Community-Aware Eviction

Louvain 2-phase modularity clustering + Guimera-Amaral cross-community bridge god-node ranking + 4-tier eviction (pinned god nodes > active-community core > out-of-domain warm > cold one-shot noise, LRU within tier; zero `malloc`):

| Geometry | VRAM Cache Budget | LRU Miss Rate | LFU Miss Rate | **Graph Policy Miss Rate** | Reduction vs LRU / LFU |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 (`40 x 192`) | 768 slots (10%) | 43.66% | 65.33% | **38.31%** | **-12.3%** / **-41.4%** |
| DeepSeek V4.1 (`40 x 192`) | 1,152 slots (15%) | 21.60% | 56.85% | **19.29%** | **-10.7%** / **-66.1%** |
| DeepSeek V4.1 (`40 x 192`) | 1,536 slots (20%) | 13.67% | 53.58% | **13.40%** | **-2.0%** / **-75.0%** |
| Qwen3.8 (`48 x 512`) | 1,966 slots (8%) | 14.98% | 53.13% | **13.81%** | **-7.8%** / **-74.0%** |
| Qwen3.8 (`48 x 512`) | 2,949 slots (12%) | 13.72% | 38.42% | **13.26%** | **-3.3%** / **-65.5%** |
| Qwen3.8 (`48 x 512`) | 4,423 slots (18%) | 13.10% | 18.99% | **12.84%** | **-1.9%** / **-32.4%** |

---

## 3. Community-Clustered Physical Disk Layout in WEX4 (`wex4/wex4_cluster_layout.py`)

Reorders WEX4 records physically by community within each layer from a `WRG1` binary graph or JSON map, preserving exact canonical tensor content digest and full `wex4.py verify` compliance (zero payload re-encoding for `RAW`; lossless `owner` re-stamping for moved `WBP1` or `--wnr4-dll` `WNR4`).

Measured on an `8L x 64E` (512-expert, 32.42 MiB) WEX4 container (`bench_disk_layout.py`, real OS unbuffered I/O, 32 community waves x 12 reps, 64 KiB/expert):

| Metric | Scattered WEX4 | **Clustered WEX4** | Gain |
|---|---:|---:|---:|
| Repack time / re-encoded payloads | — | 375.5 ms / **0** | 100% identical content digest |
| Physical runs / seeks (32 layer-community groups) | 386 runs / 354 seeks | **32 runs / 0 seeks** | **Optimal contiguity** |
| Mean inter-expert byte gap / wasted span | 181,726 B / 87.23 MB | **0 B / 0 B** | **100% eliminated** |
| Unbuffered read latency per wave | 92.4 us/wave | **62.1 us/wave** | **1.49x faster** |
| Effective unbuffered bandwidth | 5,390.6 MiB/s | **8,018.8 MiB/s** | **+48.8%** |
| Read syscalls / I/O commands per wave | 7.97 | **1.00** | **8.0x fewer I/O commands** |

---

## 4. Lossless Suffix-Graph Speculative Drafter (`#4a`) & WNR4-MX v2 CUDA Graph (`#4b`)

### #4a Lossless Suffix / Token-Transition Graph Drafter (`spec_cudagraph/wex_suffix_graph.h`)

Measured on 4 real `Wex-WRN2` files (`c/wex4.h`, `wnr4/wnr4.h`, `docs/WNR4-SPEC.md`, `wex4/research/wnr4-record/results.json`: 152,843 B -> 69,920 tokens, 8 MiB fixed arena, zero `malloc`; raw log: [`spec_cudagraph/bench_suffix_graph.log`](spec_cudagraph/bench_suffix_graph.log)):

- **Ingestion speed:** **7.60 M tok/s** (`131.7 ns/tok`).
- **Hot-loop draft latency (200k queries):** `k=4` **195.3 ns/call**, `k=8` **397.8 ns/call**, `k=16` **805.3 ns/call** (`~50 ns/drafted token`).
- **100% token-exact lossless speculative decoding speedup (tokens per model forward pass):**

| Workload | `k=4` (tok/fwd) | `k=8` (tok/fwd) | `k=16` (tok/fwd) |
|---|---:|---:|---:|
| C header (`c/wex4.h`, self-context) | **1.97x** | **2.09x** | **2.13x** |
| C header (`wnr4/wnr4.h`, self-context) | **1.98x** | **2.10x** | **2.14x** |
| Spec prose (`docs/WNR4-SPEC.md`, self-context) | **1.88x** | **1.96x** | **2.00x** |
| Structured JSON (`results.json`, self-context) | **2.92x** | **3.43x** | **3.80x** |
| Workspace-primed code (`wnr4/wnr4.h`) | **2.15x** | **2.31x** | **2.37x** |
| Code refactor/edit (file in workspace) | **4.33x** | **6.74x** | **10.02x** |

### #4b CUDA Graph Capture & Dynamic Update for `WNR4-MX v2` (`spec_cudagraph/bench_wnr4_cudagraph.cu`)

Measured on NVIDIA GeForce RTX 5090 (`sm_120`, CUDA 13.4) against 64 real Qwen3.8-Flash-Next `WNR4-MX v2` records (`G=32`, `pb=5`, raw 2,611,200 B; raw log: [`spec_cudagraph/bench_cudagraph_gpu.log`](spec_cudagraph/bench_cudagraph_gpu.log)):

- **Bit-exact verification (64/64 real records vs CPU `wnr4_decode`):** 64/64 PASS across static replay (`b=64`), pointer-swap dynamic update (`b=64`), `b=1` dynamic rotation across all 64 records, and `b=8` dynamic rotation — zero graph recapture.
- **L2-flushed single-batch kernel:** `b=1` **0.085 ms** (`30.8 GB/s`), `b=16` **0.124 ms** (`337.7 GB/s`), `b=64` **0.458 ms** (**365.3 GB/s**) — identical within `<= 0.001 ms` across standard, static graph, and dynamic graph.
- **48-layer decode burst (host-timed median of 25, Windows WDDM):**

| Batch | Standard 48x launch (`host` / `cpu_submit`) | Static 48-node Graph (`host` / `cpu_submit`) | Dynamic `48x SetParams` + Graph (`host` / `cpu_submit`) | CPU Dispatch Speedup |
|---:|---|---|---|---|
| `b=1` (125.3 MB) | 4.389 ms / 277.3 us | 4.462 ms / **21.2 us** | 4.489 ms / **68.5 us** (`0.92 us/L` SetParams) | **13.1x** static / **4.0x** dynamic |
| `b=4` (501.4 MB) | 4.540 ms / 263.1 us | **4.451 ms** (`1.020x`) / **15.8 us** | **4.472 ms** (`1.015x`) / **71.7 us** (`0.96 us/L`) | **16.7x** static / **3.7x** dynamic |
| `b=8` (1002.7 MB) | 5.150 ms / 256.4 us | **5.120 ms** (`1.006x`) / **23.6 us** | 5.151 ms / **74.8 us** (`0.95 us/L`) | **10.9x** static / **3.4x** dynamic |

## Limits

- `#1` and `#2` were benchmarked on synthetic multi-domain routing traces matching V4.1 (`40x192`) and Qwen3.8 (`48x512`) MoE geometries rather than live engine router dumps; integrating `wex_route_graph.h` into an inference engine's live prefetch/eviction loop is the next step.
- `#3` (`wex4_cluster_layout.py`) preserves 100% WEX4 v4.0 spec compliance (`owner = layer << 16 | expert` strictly increasing in record-table order), so clustering `CODEC_WNR4` records requires `--wnr4-dll` to re-stamp the `owner` bound into tile hashes; clustering a `RAW` container before WNR4 packing requires zero re-encoding.
- `#4a` was measured on real source/spec/JSON files of this repository with a greedy exact-match verifier (simulating target-model verification cost at zero-overhead draft); end-to-end tok/s gain in an LLM engine depends on batch-verification efficiency of `k+1` tokens on the target GPU.
- `#4b` shows that standalone WNR4-MX v2 kernels already overlap WDDM launch latency (`1.00x–1.02x` wall delta on isolated bursts); the primary gain is **3.4x–16.7x lower CPU dispatch** and full capturability inside whole-model LLM decode CUDA Graphs.
