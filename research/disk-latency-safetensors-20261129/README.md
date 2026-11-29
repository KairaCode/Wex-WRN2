# Same-drive NVMe latency: safetensors vs WEX4 (2026-11-29)

**Question.** On the same NVMe drive (`U:`, SK hynix PCIe 4.0 x4), how does per-expert read latency (`p50`, `p95`, `p99`) and effective weight throughput compare between reading a routed expert from published `safetensors` shards (6 separate 8-byte-aligned tensors per expert, separated by 373 MB–2.98 GB between scales and weights) and reading the same expert from a `WEX4` container (1 single 4 KiB-aligned read)?

**Method.** `probe_st_vs_wex.py` opens the real DeepSeek V4.1 REAP-192 safetensors shards and the real `WEX4 + WNR4` container (`122.87 GB`, 7,680 records, 18,800,640 B decoded per expert) on `U:` with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` (read-only, OS page cache bypassed identically for every arm, no engine running). All four arms read the **same 160 random experts** (`--seed 20261129`) at `QD = 1, 2, 4, 8, 16`:

- `safetensors_6r`: 6 unbuffered 4 KiB-aligned bounding reads per expert (one per tensor: `w1/w2/w3` scale and weight).
- `safetensors_2r`: best-case coalesced safetensors reader (2 unbuffered reads per expert: 1.1 MiB contiguous scales + 17.7 MiB contiguous weights).
- `wex4_raw_1r`: 1 single 4 KiB-aligned unbuffered read of the exact decoded expert size (18,800,640 B) from the container (isolates the 1-read layout gain).
- `wex4_wnr4_1r`: 1 single 4 KiB-aligned unbuffered read of the compressed WNR4 record (~16.0 MB, `0.851x` of raw).

## Results (`results.log`, `results.json`)

| Arm | QD | reads / expert | disk GB/s | effective GB/s | p50 ms | p95 ms | p99 ms | mean ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `safetensors_6r` | 1 | 6.0 | 4.81 | 4.81 | **3.88** | 4.11 | 4.32 | 3.91 |
| `safetensors_2r` | 1 | 2.0 | 5.28 | 5.27 | **3.53** | 3.69 | 3.97 | 3.56 |
| `wex4_raw_1r` | 1 | 1.0 | 5.48 | 5.48 | **3.25** | 4.14 | 4.38 | 3.42 |
| `wex4_wnr4_1r` | 1 | 1.0 | 5.42 | **6.37** | **2.78** | 3.65 | 3.97 | 2.95 |
| `safetensors_6r` | 2 | 6.0 | 5.94 | 5.93 | 6.22 | 7.23 | 7.69 | 6.31 |
| `safetensors_2r` | 2 | 2.0 | 6.24 | 6.23 | 5.99 | 6.77 | 7.94 | 6.01 |
| `wex4_raw_1r` | 2 | 1.0 | 6.56 | 6.56 | 5.70 | 5.87 | 6.03 | 5.70 |
| `wex4_wnr4_1r` | 2 | 1.0 | 6.55 | **7.70** | **4.85** | 5.05 | 5.17 | 4.86 |
| `safetensors_6r` | 4 | 6.0 | 6.44 | 6.43 | 11.62 | 13.10 | 13.42 | 11.61 |
| `safetensors_2r` | 4 | 2.0 | 6.49 | 6.48 | 11.49 | 14.39 | 15.43 | 11.53 |
| `wex4_raw_1r` | 4 | 1.0 | 6.56 | 6.56 | 11.41 | 11.55 | 11.61 | 11.34 |
| `wex4_wnr4_1r` | 4 | 1.0 | 6.56 | **7.71** | **9.70** | 9.86 | 10.03 | 9.65 |
| `safetensors_6r` | 8 | 6.0 | 6.56 | 6.55 | 22.86 | 25.54 | 26.60 | 22.72 |
| `safetensors_2r` | 8 | 2.0 | 6.57 | 6.57 | 22.82 | 25.16 | 27.44 | 22.43 |
| `wex4_raw_1r` | 8 | 1.0 | 6.56 | 6.56 | 22.82 | 23.03 | 23.13 | 22.40 |
| `wex4_wnr4_1r` | 8 | 1.0 | 6.56 | **7.70** | **19.42** | 19.56 | 19.61 | 19.05 |
| `safetensors_6r` | 16 | 6.0 | 6.58 | 6.57 | 45.70 | 48.08 | 49.34 | 44.78 |
| `safetensors_2r` | 16 | 2.0 | 6.57 | 6.57 | 45.64 | 48.31 | 50.94 | 43.75 |
| `wex4_raw_1r` | 16 | 1.0 | 6.55 | 6.55 | 42.58 | 66.15 | 82.42 | 43.84 |
| `wex4_wnr4_1r` | 16 | 1.0 | 6.55 | **7.70** | **33.99** | 58.95 | 63.48 | 37.46 |

## Reading

- **QD1 (single demand miss):** collapsing 6 unaligned tensor reads into 1 aligned WEX4 RAW read cuts `p50` latency by **16.2%** (`3.88 → 3.25 ms`, `+14%` effective GB/s, matching the M0 CPU decode gain of `+13–14%`); adding WNR4 compression cuts `p50` by **28.4%** (`3.88 → 2.78 ms`, `+32.4%` effective GB/s).
- **QD2–QD8:** all uncompressed arms hit the PCIe 4.0 drive ceiling (`6.56 GB/s`), while `WEX4 WNR4` delivers **7.70–7.71 GB/s** of decoded weights (`+17.4%` above the drive's raw bandwidth) with lower `p50` and `p99` at every depth. Note: this measures disk I/O only; WNR4 records also require GPU decode (`~0.11 ms` per V4.1 record at `G=32` v2).
