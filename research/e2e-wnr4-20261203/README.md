# End-to-End WEX4 Production Containers & RTX 5090 Inference (2026-12-03)

> **Note of 2026-12-04 (the run folder is frozen; no number below or in `results.json` was changed).** How to read this run:
> - `safetensors_bytes` (181370000000) and `prev_g8_file_bytes` (56850000000) in `results.json` are rounded values, not byte counts. The exact size of the `G=8` file is 56,847,855,616 B (the published file, [docs/reports/published-containers-20261204.md](../../docs/reports/published-containers-20261204.md)); the exact size of the GLM-5.3 safetensors shards is not recorded.
> - Neither this README nor `results.json` gives a run count. Read every figure as one run unless a range is given; for the ranges (`4.30 – 5.52 s`, `1.91 – 2.32 s`) the number of runs is not recorded.
> - No raw log is tracked in this folder, and the engine build that produced the engine-side figures is not public (the maintainer's install log has no entry after 2026-11-29: [docs/reports/engine-profiles-20261204.md](../../docs/reports/engine-profiles-20261204.md)). The engine-side figures are therefore reported without a tracked log and are not verified here ([CONTRIBUTING.md](../../CONTRIBUTING.md), rule 5).
> - The GLM-5.3 cold decode is a wall time (`69.7 s` against `33.7 s`) with no token count, so it cannot be turned into tok/s or compared with another decode figure.
> - The Qwen3.8 figures of section 3 (cold startup, prefill, tok/s) measure engine changes (trunk cache, prefill rows, samplers, MTP) on the WEX4 `G=32` container; they are not an A/B of WEX against RAW or safetensors. Only the GLM-5.3 warmstart and cold decode of section 1 compare the WEX4 container with the safetensors shards.
> - `+70.4%` is `163.27` against the `MTP=0` run with the CPU sampler (`95.84 tok/s`). Against the `MTP=0` run with the in-kernel GPU sampler of the row above (`122.18 tok/s`) the same `163.27` is +33.6% (arithmetic on the two figures, not a separate measurement).
> - The production `G=32` file is 0.8777 of the decoded bytes; the `G=32` build of 2026-12-02 in [research/libwex-wnr4-20261202](../libwex-wnr4-20261202/README.md) is 0.8767 of the WEX4 RAW file, another denominator and another file ([docs/reports/wnr4-restamp-20261128.md](../../docs/reports/wnr4-restamp-20261128.md)).

Tracked summary of two production container deployments and end-to-end engine benchmarks run on 2026-12-03 on the lab desktop (AMD Ryzen 9 7950X3D, 32 GB DDR5-6200, NVIDIA GeForce RTX 5090 32 GB `sm_120`, Windows 11, MSYS2 UCRT64 gcc 16.2 + CUDA 13.4). Structured numbers live in [`results.json`](results.json).

> **Scope note.** Container byte counts, header fields, roots, and `wex4_verify` checks were measured directly on the built WEX4 containers. The end-to-end engine numbers (`tok/s`, startup seconds, prefill latency) were measured on the maintainer's engine tree (`qwen38` and `glm53` + `coli_cuda.dll`) reading those containers; the engine source itself lives outside this repository.

## 1. GLM-5.3-Flash-Uncensored 321B-A15B (`WEX4 + WNR4-I4`)

Converted all **12,384** INT4-g64 routed experts (`74,304` tensors, `175,305,129,984 B` decoded, `181.37 GB` safetensors shards) into a single compliant WEX4 v4.0 container using codec 8 (`WNR4-I4`, kind 3):

- **Container size:** `146,603,069,440 B` (**146.60 GB** / `136.53 GiB`) — **0.8363** of decoded expert bytes (**-28.70 GB** / `-16.4%`), **-34.77 GB** (`-19.2%`) vs the safetensors directory.
- **Root:** `f588c9192b11f0d1e7c2caae2917cef8cb0448cec62f97ff15a2f642b3a11e94` (`wex4_verify` 16 threads: **EXIT 0**, `146.59 GB` verified).
- **Single-NVMe Gen3 engine A/B (`glm53`, async overlapped Windows Direct I/O, persistent 4 KiB-aligned scratch):**
  - Warmstart: `17.8 s` (safetensors) → **`15.2 s`** (`-14.6%`).
  - Cold decode wall time: `69.7 s` (safetensors) → **`33.7 s`** (**`2.07x` faster**).
  - Greedy parity: **100% bit-exact** against the original safetensors shards.

## 2. Qwen3.8-Flash-Next 125B-A6B (`WEX4 + WNR4-MX v2 G=32 pb=5`)

Upgraded the production dual-NVMe (`U:` Gen4 + `C:` Gen5) mirror container from pre-bit `G=8` (`56.85 GB`) to compliant **`WNR4-MX v2` (`G=32`, `pb=5`, `required_features = 0x4`)**:

- **Container size:** `56,326,574,080 B` (**56.33 GB** / `52.46 GiB`) vs `64,172,851,200 B` decoded (**0.8777** of raw, `-520 MB` vs `G=8`, `4x` fewer tiles, `0` RAW fallbacks).
- **Root:** `bf8616b3de951c76b402b8aecd1cd3328f2165e73bb8fc43f998f0e42fbc1466` (`24,576 / 24,576` experts byte-exact + `wex4_verify` EXIT 0).
- **Direct-to-VRAM warmstart (`8,832` masked experts, `21.65 GiB`, dual-NVMe overlapped WEX waves):** **`1.91 – 2.32 s`**.

## 3. End-to-End RTX 5090 Inference Progression (Qwen3.8 125B-A6B on `WNR4-MX v2`)

Measured in `--serve` mode (200-token decode, 100% VRAM hit rate on `mask_mix184` / `mask_168`):

| Stage / Optimization | Metric | Before | After | Delta / Parity |
|---|---|---:|---:|---|
| Pre-quantized Gen5 int8 trunk cache (`3.97 GiB`, SHA-256) | Cold startup | `11.55 s` | **`4.30 – 5.52 s`** | **-52% to -63%** (RSS `10.01 → 5.62 GB`, bit-exact) |
| Prefill batching (`COLI_CUDA_CHAIN_ROWS=256 → 512`) | 1,365-tok prefill | `960.6 tok/s` (`1.421 s`) | **`1,100.0 tok/s`** (`1.241 s`) | **+14.5%** (`8,832/8,832` experts still fit) |
| `top_p = 1.0` CPU sampler (exponent-bucket + OpenMP) | Decode (`top_p=1.0`) | `31.05 tok/s` | **`103.30 tok/s`** | **3.33x** (`2,860 / 2,860` exact unit tests) |
| In-kernel GPU RNG draw + `v_cut` filter (`cc_sample_rows`) | Decode (`temp=0.6, top_p=0.95`) | `95.84 tok/s` (CPU) / `109.10` (v1) | **`122.18 tok/s`** | **+27.5%** vs CPU (`199/199` on GPU, `0` fallbacks) |
| CUDA MTP draft head (`512` MXFP4 experts in pinned host RAM, `0 MB` VRAM) | Decode (`temp=0.6, top_p=0.95`, `mask_mix184`) | `29.6` (CPU MTP) / `95.84` (`MTP=0`) | **`163.27 tok/s`** (`2.76 ms/MTP`) | **+70.4%** vs `MTP=0`, **5.5x** vs CPU MTP (100% lossless) |
| CUDA MTP draft head (pinned `0 MB` VRAM / `Q38_MTP_VRAM=1`) | Decode greedy (`temp=0`) | `38.5` (CPU MTP) / `119.64` (`MTP=0`) | **`138.23` / `151.99 tok/s`** (`1.02 ms/MTP`) | **+15.5% / +27.0%** vs `MTP=0` (**100% bit-exact**) |
