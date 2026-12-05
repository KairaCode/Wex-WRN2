# Integration guide: WEX4 containers in a colibri engine

Older reports cite sections 1 to 14 of this guide as it stood on 2026-11-09 (WEX1, WEX2 and WNR2, engine quotes of that date, the deployment log of that week). That text is now the dated report [reports/colibri-integration-20261109.md](reports/colibri-integration-20261109.md), with the same section numbers. This page is the current guide: WEX4 containers with RAW or WNR3 records, as the maintainer's application runs them on 2026-11-13, and, since 2026-12-04, how to read a container with WNR4 records (codec 8) today: section 10.

What each piece is and how a record travels from the drive to the GPU: [ARCHITECTURE.md](ARCHITECTURE.md). The bytes: [WEX4-SPEC.md](WEX4-SPEC.md) and [WNR3-SPEC.md](WNR3-SPEC.md).

## 1. What you need

**From `c/`** (copy the files into the colibri `c/` folder at the same relative paths, so that their `../` includes resolve):

| Role | Files |
|---|---|
| format and codecs (always) | `wex_format.h`, `wex_neural_rans.h`, `wex_palette.h` |
| WEX4 reader (always, for WEX4 files) | `wex4.h` |
| CPU decoder and helper loader | `wex_decode.c`, `wex_decode.h`; `wex_fast_decode.h` (the fast WNR3 CPU decoder that `wex_decode.c` calls) |
| engine stores | `qwen38_wex.h` (included by the qwen38 engine), `glm53_wex.h` and `inkling2/inkling_wex.h` (the glm53 and inkling2 engines; since 2026-12-04, section 10) |
| WNR4 decoders (for codec 8) | `third_party/wnr4/` (copies of the `wnr4/` headers; `wex_decode.c` and the helper include them) |
| CUDA helper source | `wex_cuda.cuh`, `tools/wex_cuda_bridge.cu` |
| tools | `tools/repack_v4_wex.py`, `tools/repack_q38_mxfp4_wex.py`, `tools/build_nr3.py`, `tools/wex_nr3_tools.c`, `tools/wex4_verify.c` (and `tools/wex_neural_rans.py`, `tools/wex_palette.py`, which `repack_v4_wex.py` loads) |
| tests | `tests/test_wex_format.c`, `tests/test_wex4_verify.c`, `tests/wex4_fixture.h`, `tests/test_wex_fast_decode.c`, `tests/wnr3_fixture.h`, `tests/test_wex_wnr4.c` with `tests/wnr4_fixture.h`; the engine tests `tests/test_v4_wex_nr3.c` and `tests/test_qwen38_mxfp4.c` need the engine sources ([ARCHITECTURE.md](ARCHITECTURE.md), section "The `c/` folder") |

`c/expert_store_wex.c` is colibri's standalone expert store for WEX1-WEX3; it does not read WEX4.

**The CUDA helper** `kaira_wex_cuda.dll` is optional for RAW records and required for WNR3 records on the GPU. It reports ABI 1 and its features with `wex_cuda_helper_features()`:

| Bit | What it adds | Who needs it |
|---|---|---|
| 1 | `wex_cuda_decode_to_device`: decode straight into VRAM | `COLI_WEX_GPU_DIRECT=1/2` |
| 2 | `wex_cuda_host_register` / `_unregister` | page-locked staging (optional) |
| 4 | WNR2 records (codec 4) and `wex_cuda_register_model` | any WNR2 container |
| 8 | `wex_cuda_decode_batch_to_device`: a batch of records in one call | `V4_WEX_BATCH=1`, `V4_PREWARM_BATCH=1` |
| 16 | WNR3 records (codec 5) in every decode entry point | any WNR3 container |
| 32 | `wex_cuda_decode_batch_to_host`: a batch decoded on the GPU into host buffers | the qwen38 store's load waves of WNR3 records |
| 64 | WNR4 kinds MX and NV (codec 8): `wex_cuda_register_wnr4_model`; then `wex_cuda_decode_to_host` and the entry points of bits 1, 8, 32 and 256 also take codec-8 records | the V4 and qwen38 engines on a WNR4-MX container |
| 128 | WNR4 kind I4 (codec 8): `wex_cuda_register_wnr4_i4_model`, `wex_cuda_decode_wnr4_i4_batch_to_host` | the qwen38, glm53 and inkling2 engines on a WNR4-I4 container |
| 256 | `wex_cuda_decode_batch_to_host_scratch`: a batch decoded into host scratch buffers with one synchronization (on a failure the destination may have been written) | the qwen38 store's load waves, when the helper has it |
| 512 | WNR4 kind GG (codec 8): `wex_cuda_register_wnr4_gg_model`, `wex_cuda_decode_wnr4_gg_batch_to_host` | no engine calls it |
| 1024 | `wex_cuda_decode_wnr4_i4_batch_to_device`: kind I4 decoded straight into device buffers; resolved only together with bit 128 | no engine calls it |

The bridge in `c/tools/` reports 2047 (all eleven bits) since the `c/` sync of 2026-12-04, as the engine tree's helper does; before that sync it reported 319 (bits 1 to 32 and 256), with 64 and 128 reserved ([reports/c-mirror-sync-20261204.md](reports/c-mirror-sync-20261204.md)). `c/wex_decode.c` resolves each entry point by name only when its bit is set. The full helper API of bits 1 to 32 is in [WNR2-REFERENCE.md](WNR2-REFERENCE.md), section 10; codec 8 in the helper: [WEX4-SPEC.md](WEX4-SPEC.md) section 13.4 and [WNR4-SPEC.md](WNR4-SPEC.md) section 8.

**The helper's GPU memory.** Its workspaces are allocated outside the backend's VRAM accounting, so the VRAM reserve must cover them. Since 2026-11-16 they come from process-wide pools: a call leases one and gives it back, so the helper holds one workspace per call in flight (a batch call: 8 lanes, about 287 MiB for V4.1 records), however many threads call it, and never frees them. A helper built before that kept them per thread and leaked them when the engine's reader threads exited (on Windows the thread-exit `cudaFree` fails): in one DeepSeek V4.1 run on an 8 GB RTX 3070 free VRAM fell to 6 MiB and 591 records went to the CPU. With the pooled helper, the same container (V4.1 REAP-192 on NVMe, RTX 3070, Windows 10, Intel Core i7-7700K, 8 greedy tokens, one run each) decoded 2257 records on the helper and 0 on the CPU in 35.2 s (0.23 tok/s) with the CPU engine, against 1500 and 757 in 57.9 s before, and 2198 and 0 in 48.0 s with the Vulkan backend. These engine numbers come from colibri pull request #2883, which made the same fix; this repository has no engine run of its own. [WNR2-REFERENCE.md](WNR2-REFERENCE.md) section 10, "Helper memory footprint", has the details.

## 2. Build

**CPU checks, from this repository.** `bash scripts/check_all.sh` builds and runs every test that needs no engine tree and no GPU, and ends with `all checks passed`. Windows: MSYS2 UCRT64 or MINGW64 `gcc` and Python 3 on `PATH`, run from Git Bash or an MSYS2 shell. Linux: `gcc`, Python 3 and `PYTHON=python3` (checked by CI on ubuntu-24.04, x86-64 and ARM64). macOS: Python 3, `PYTHON=python3` and a Homebrew GNU gcc named in `CC` (for example `CC=gcc-15`; the `gcc` of Xcode is Apple clang, without OpenMP), or Apple clang (`CC=clang`) with the `libomp` of Homebrew named in `WEX_OPENMP`, as the `macos-clang` CI job does (the line is in `scripts/build_cpu_check.sh`). The CPU is x86-64 with AVX2 (one test builds with `-march=haswell`) or, under Linux or macOS, 64-bit ARM, where that test builds the NEON kernel of the fast decoder instead (the `linux-arm` and `macos` CI jobs).

**The helper and the GPU checkers, from this repository (Windows):**

```bat
integration\build\build_wex_windows.cmd [OUT_DIR]
```

It needs MSVC (found with `vswhere`, or set `VCVARS` to a `vcvars64.bat`), the CUDA toolkit (`NVCC`, default `nvcc` on `PATH`) and a target (`ARCH`, default `sm_120`; set `ARCH=sm_86` for an RTX 30 card, for example). Below sm_80 `wex_cuda.cuh` replaces `cp.async` with a plain load and store; that build has not run on such a GPU. Outputs: `kaira_wex_cuda.dll`, `test_decode_batch.exe`, `check_container.exe` in `OUT_DIR` (default `out\`), and the archived WNR2 encoder DLL (`archive\nr2\wex_nr2_tools.dll`).

**In the engine.** The engine compiles `wex_decode.c` into its executable and includes `wex4.h`; the qwen38 engine includes `qwen38_wex.h`, which includes `wex_decode.c` itself. How the engine's Makefiles do it: `integration/build/*.wex-excerpt.mk`, and section 4 of the [2026-11-09 guide](reports/colibri-integration-20261109.md).

## 3. Make a container

From a checkpoint to a verified WEX4 file. Every command runs from the repository root with `python -I`; the tools need only the standard library, except `repack_q38_mxfp4_wex.py` (numpy).

1. **WEX1 from safetensors.** DeepSeek V4 or V4.1 (MXFP4 routed experts): `python -I c/tools/repack_v4_wex.py --model-dir <checkpoint> --output experts.wex`. Qwen3.8 MXFP4 (AMD Quark checkpoint): `c/tools/repack_q38_mxfp4_wex.py`; its `--help` lists its options. A WEX1 file holds every expert as a RAW record (codec 0), one 4096-aligned slab each.
2. **WNR3 records (optional).** `python -I c/tools/build_nr3.py <wex_nr3_tools.dll> experts.wex container experts.nr3.wex --layers 0,1,... --train L:E,... --cz` trains a WNM2 model on the listed experts and writes every record as WNR3 into a WEX3 file, checking each one on the CPU. `--cz` (canonical zero) stores FP4 -0 as +0: smaller and value-exact, but the WEX1 bytes can then only be rebuilt from the checkpoint. Build the DLL with `gcc -O2 -shared c/tools/wex_nr3_tools.c -o wex_nr3_tools.dll`. Whether WNR3 pays depends on the machine: on the test machine it made the V4.1 container 0.854 of raw, but slowed Qwen3.8 down ([BENCHMARKS.md](BENCHMARKS.md)).
3. **WEX4, in place.** `python -I wex4/wex4_convert.py upgrade experts.wex` appends the index and the old header page and table to the file and rewrites its first 4096 bytes; the records do not move. `--names qwen38` gives Qwen3.8's tensor names. `downgrade` restores the file byte for byte. On the 123 GB V4.1 file the upgrade appended 6,717,440 B.
4. **Verify.** `python -I wex4/wex4.py verify experts.wex --dll wex4/out/wex4_tools.dll` checks the header, the index and every hash, and decodes every record. `c/tools/wex4_verify.c` only hashes, on 8 threads (64 GB in 7-11 s on the test machine), and prints the line to pin:

   ```sh
   gcc -O2 -fopenmp c/tools/wex4_verify.c -o wex4_verify.exe
   ./wex4_verify.exe experts.wex       # exit 0 pass, 1 mismatch, 2 not WEX4, 3 out of memory; prints COLI_WEX_ROOT=<64 hex>
   ```

5. **Mirror (optional).** Copy the file byte for byte to another drive, under the same file name. Two copies are the same container when their header pages are equal; `wex4_verify` prints the same root for both.

## 4. Wire an engine

- **Qwen3.8.** `c/qwen38_wex.h` is the complete store: WEX1, WNR3 and WEX4, mirrors, split reads, the root pin and the first-read SHA-256. Its header comment documents every variable. The rest of the qwen38 engine (`qwen38.c`, `qwen38_core.h`) is not in this repository.
- **DeepSeek V4 / V4.1.** The store is in the engine's `deepseek_v4.c`, which is not in this repository. What it takes to add WEX4 to it:
  - the WEX1-WEX3 store first: [integration/](../integration/README.md) has the engine excerpts of 2026-11-09 (levels A to C of the [2026-11-09 guide](reports/colibri-integration-20261109.md), section 5) and, for stock colibri 561966ec, `upstream-561966ec-levelA.patch`;
  - then the three WEX4 patches, in order: `engine-wex4-loader-75932c1.patch` (open a WEX4 file, pin the root), `engine-wex4-first-read-4ba5568.patch` (SHA-256 at the first read) and, for qwen38 only, `engine-q38-wex4-loader-de17198.patch`;
  - then what came after them, shown in `integration/engine/deepseek_v4.wex4.wex-excerpt.c`: the refusal of a legacy file under a pinned root, the hash pool, sub-reads and the batched tier prewarm.

  The patches are engine commits with the paths of the maintainer's tree (`src/colibri/c/...`); they apply to a tree with that layout, and are the reference for a port to another one.
- **A new engine.** Open the file with `wex4_parse_header` and `wex4_open` (`c/wex4.h`), read a record's extent from the record table, read it with one aligned read, check its SHA-256 the first time (`wex4_sha256` against the index), and decode it with `wex4_decode_record` or, for WNR3 on the GPU, the helper. `wex4/wex4.py` shows the same steps in Python.

## 5. Environment

Every variable that changes how a WEX file is opened or read, with its default in the engine code of 2026-11-13. "deepseek_v4.c" means the DeepSeek engine, not in this repository.

| Variable | Default | Effect | Read in |
|---|---|---|---|
| `COLI_WEX_PATH` | DeepSeek: `<model_dir>\v4_flash_experts.wex`, opened if it exists; `c/expert_store_wex.c`: the same file name, with `/` as the separator off Windows; qwen38: unset (no container) | the container | `deepseek_v4.c`; `c/qwen38_wex.h`; `c/expert_store_wex.c` |
| `COLI_WEX_EXTRA_MIRRORS` | unset | `;`-separated folders that hold a byte copy under the same file name; up to three | `deepseek_v4.c`; `c/qwen38_wex.h` |
| `COLI_MODEL_MIRROR` | unset | DeepSeek: `;`- or `,`-separated folders with copies of the safetensors shards (for the shard dual-SSD route) and/or of the container; each one holding a matching container under the same file name becomes a container mirror, ahead of those of `COLI_WEX_EXTRA_MIRRORS` (up to three in all). `c/expert_store_wex.c`: one folder (the whole value), whose copy of the container is the mirror. qwen38 does not read it | `deepseek_v4.c`; `c/expert_store_wex.c` |
| `COLI_WEX_WEIGHTS` | qwen38: equal shares. DeepSeek: equal shares with 2 or 3 mirrors; with one mirror and no valid list, the shard dual-SSD route (`coli_st_expert_route`), which sends every read to the primary unless `COLI_MODEL_MIRROR` registers shard copies, so always set it | read split over primary and mirrors, one positive weight per copy (`38,62` on the test machine); an expert always goes to the same drive. A wrong count is ignored with a log line | `deepseek_v4.c`; `c/qwen38_wex.h` |
| `COLI_DISK_WEIGHTS` | DeepSeek: a start-up probe of the drives ([2026-11-09 guide](reports/colibri-integration-20261109.md), section 5.5); `c/expert_store_wex.c`: `58,42` | two weights, primary and mirror: the split of the shard dual-SSD route, which the DeepSeek engine takes for one mirror without `COLI_WEX_WEIGHTS`, and of the standalone store | colibri's `coli_st_mirror_setup`, called from `deepseek_v4.c`; `c/expert_store_wex.c` |
| `COLI_WEX_ROOT` | unset | 64 hex digits: a WEX4 file with another root is refused; under a pin, a file that is not WEX4 is refused too (DeepSeek falls back to the safetensors, qwen38 stops) | `deepseek_v4.c`; `c/qwen38_wex.h` |
| `COLI_WEX_VERIFY` | DeepSeek: on when `COLI_WEX_ROOT` is set, else off; qwen38: 0, whatever the root; glm53: off unless the value's first character is not `0` (`01` stays off), whatever the root; inkling2: on when `COLI_WEX_ROOT` is set or mirrors are read, else off; a value that is set is read as a number, on when not 0 | `1` = SHA-256 of a record's stored bytes against the index. DeepSeek, qwen38 and inkling2 hash a record at its first read; glm53 hashes every read. On a mismatch DeepSeek keeps the record refused and serves it from the safetensors, qwen38 stops, and glm53 and inkling2 end the process (`exit(1)`) | `deepseek_v4.c`; `c/qwen38_wex.h`; `c/glm53_wex.h`; `c/inkling2/inkling_wex.h` |
| `COLI_WEX_GPU_DIRECT` | 0 | DeepSeek: 1 = misses outside RAM are decoded straight into VRAM; 2 = the next-layer prefetcher too. Needs helper bit 1 and a backend with the fp4 mirror exports, else it logs and stays on the host slab | `deepseek_v4.c` |
| `COLI_WEX_GPU_DIRECT_PREFETCH_RANK` | 6 | mode 2: prefetch guesses below this rank go to VRAM | `deepseek_v4.c` |
| `COLI_WEX_GPU_DIRECT_POOL` | 32 (0 to 256) | mode 2: resident VRAM mirrors the prefetcher may take over | `deepseek_v4.c` |
| `V4_WEX_BATCH` | 0 | 1 = a layer's misses decoded in one helper call (bit 8); needs `COLI_WEX_GPU_DIRECT>=1` | `deepseek_v4.c` |
| `V4_WEX_SUBREADS` | 1 (off), clamped to 1-16 | N = each drive's part of a record read as N overlapped sub-reads; with a mirror, host reads and batches are also cut across both drives | `deepseek_v4.c` |
| `V4_WEX_STRIPE` | 0 | 1 = a demand batch reads each record from both drives at once, cut on a 4096-byte page by `COLI_WEX_WEIGHTS` | `deepseek_v4.c` |
| `COLI_WEX_STRIPE` | 0 | qwen38: the same for a decode step's lone miss | `c/qwen38_wex.h` |
| `V4_WEX_SHA_ASYNC` | 0 | 1 = the first-read SHA-256 runs on 4 hash threads while records decode; a record is published only after its hash passes. Reserves 4 record copies of RAM | `deepseek_v4.c` |
| `COLI_V4_TIER_PREWARM_AHEAD` | 1 (off), at most 8 | the VRAM tier prewarm reads N records ahead on parallel threads. The prewarm itself runs only with `COLI_V4_TIER_PREWARM=1` (default off), and so does `V4_PREWARM_BATCH` | `deepseek_v4.c` |
| `V4_PREWARM_BATCH` | 0 | 1 = the tier prewarm reads batches of 8 records, two batches deep, through the batch decode; needs `V4_WEX_BATCH=1` and `COLI_WEX_GPU_DIRECT>=1`, else it logs and goes one record at a time | `deepseek_v4.c` |
| `COLI_WEX_RAM_CACHE_GB` | 0 | RAM cache of compressed records (needs `COLI_WEX_GPU_DIRECT>=1`); `COLI_WEX_RAM_CACHE_PIN` (default on) and `COLI_WEX_RAM_CACHE_VERIFY` (default 0) tune it | `deepseek_v4.c` |
| `WEX_READ_RETRY` | off | `1` = one retry after 16 ms when a direct read fails | `deepseek_v4.c`; `c/expert_store_wex.c` |
| `COLI_WEX_CUDA_LIB` | `kaira_wex_cuda.dll` next to the executable | another helper; `0` = CPU decoder only | `c/wex_decode.c` |
| `COLI_WEX_FAST_DECODE` | on | `0` = WNR3 records that decode on the CPU go to the reference decoder instead of the fast one of `c/wex_fast_decode.h` (same bytes and verdicts; the CPU also needs the decoder's AVX2 or NEON kernel, else the reference runs) | `c/wex_decode.c` |
| `DSV4_CUDA_MOE_MASKED` | unset | not 0 = the CUDA backend's masked DeepGEMM MoE path, which is not proven value-exact: a canonical-zero (`--cz`) container is then refused at open | `c/wex_decode.c` (`coli_wex_container_refused`, called by all three open paths: DeepSeek, qwen38 and `c/expert_store_wex.c`) |
| `Q38_MXFP4_DIR` | unset | qwen38: read the Quark shards directly, no container (a check, not the fast path) | `c/qwen38_wex.h` |
| `Q38_ASYNC_MISS` | 0 | qwen38 with `QT_GPU_MISS=2`: a decode step's misses are read on the loader thread, and each goes to the GPU as soon as its read lands | engine `qwen38_core.h` |

What the two engine profiles set on 2026-11-13: [STATUS.md](../STATUS.md).

## 6. Mirrors and split reads

- A mirror is a byte copy of the container on another drive, under the same file name, in a folder listed in `COLI_WEX_EXTRA_MIRRORS` or `COLI_MODEL_MIRROR`: the DeepSeek engine takes both lists, up to three mirrors; qwen38 only `COLI_WEX_EXTRA_MIRRORS`; the standalone store `c/expert_store_wex.c` one `COLI_MODEL_MIRROR` folder. A copy whose header page differs is ignored with a log line.
- Each (layer, expert) goes to one drive, picked by a hash weighted with `COLI_WEX_WEIGHTS`. Weights proportional to the drives' measured speed are a starting point: on the test machine `38,62` matches U: (PCIe 4) against C: (PCIe 5), and the second drive gave V4.1 +49% decode ([BENCHMARKS.md](BENCHMARKS.md)). In the DeepSeek engine, one mirror without `COLI_WEX_WEIGHTS` takes the shard dual-SSD route instead (`coli_st_expert_route`), which sends every read to the primary unless `COLI_MODEL_MIRROR` registers shard copies: always set it, and check that the log shows `[v4_wex] read split over 2 drives`.
- Splitting one record across both drives (`V4_WEX_STRIPE=1`) measured -8.7% on V4.1, so it stays off; sub-reads (`V4_WEX_SUBREADS=4`) measured +7.7% and are on in the `v41gpu` profile.
- Pick the read size and queue depth with `c/tools/wexio_probe.py` (Windows, read-only; `--self-test` first). It refuses to run while the application or an engine is running, and its default inputs are the test machine's container paths: pass `--file LABEL=PATH` once per drive (for example `--file C=X:\a.wex --file U=Y:\b.wex`) for yours.

## 7. Integrity

- **At open** the header page and the index are hashed and validated; with `COLI_WEX_ROOT` set, the root must match.
- **At the first read of a record** (DeepSeek with a pinned root or `COLI_WEX_VERIFY=1`; qwen38 with `COLI_WEX_VERIFY=1`), its stored bytes are hashed against the index. Whole and split reads are tracked apart, so a record read once whole and once striped is hashed in both layouts.
- **A record that fails** is refused for the rest of the process: DeepSeek serves that expert from the safetensors, qwen38 stops the engine.
- **A legacy file under a pin** (WEX1-WEX3: no root, no record hashes) is refused: DeepSeek falls back to the safetensors, qwen38 stops.
- **Inside every WNR3 record** each rANS stream checks a 23-bit hash as it decodes, on the CPU and on the GPU, whether or not the SHA-256 is on.
- Pin the root from a source the file's writer cannot change. What the hashes do not protect against: [SECURITY.md](../SECURITY.md) and [WEX4-SPEC.md](WEX4-SPEC.md), sections 8.4 and 9.

## 8. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| no `[v4_wex]` line at all | no file at `COLI_WEX_PATH` (or at the default path); this is silent by design | check the path |
| `Invalid or incompatible container ...; using safetensors` | header or table invalid, layer or expert count different from the model, truncated copy | `wex4.py verify` or `wex4_verify`; compare roots |
| `WEX4 root ... is not the pinned COLI_WEX_ROOT` | another file, or a changed one | run `wex4_verify` on the file and compare the printed root with the pin |
| `a container that is not WEX4 is not the pinned COLI_WEX_ROOT` | a WEX1-WEX3 file under a pin | upgrade it to WEX4, or unset the pin |
| `Ignoring mismatched mirror` | the copy differs from the primary | recopy and verify it |
| `COLI_WEX_WEIGHTS '...' ignored` | the count is not 1 + mirrors, or a weight is not positive | fix the list |
| no `[v4_wex] read split over N drives` line with one mirror | `COLI_WEX_WEIGHTS` unset: the DeepSeek engine takes the shard dual-SSD route, which sends every read to the primary unless `COLI_MODEL_MIRROR` registers shard copies | set it to two weights |
| `COLI_WEX_GPU_DIRECT needs ... staying on the host slab path` | the helper lacks bit 1, or the backend lacks the fp4 mirror exports | rebuild the helper or the backend |
| `V4_PREWARM_BATCH needs V4_WEX_BATCH=1 and COLI_WEX_GPU_DIRECT>=1` | the batch path is off | set both, or drop the switch |
| a WNR3 container is refused, or decodes on the CPU at about 33 MB/s | no helper, or one without bit 16 | put a current `kaira_wex_cuda.dll` next to the engine |
| `[...] value-exact (canonical-zero) container refused: DSV4_CUDA_MOE_MASKED is not proven value-exact` | a container built with `--cz`, and `DSV4_CUDA_MOE_MASKED` set and not 0 | unset `DSV4_CUDA_MOE_MASKED`, or use a container built without `--cz` |
| free VRAM falls during a run and more and more records come back from the helper with status 1 and decode on the CPU | a helper built before 2026-11-16, whose per-thread workspaces leak when engine threads exit | rebuild the helper from the current `c/tools/wex_cuda_bridge.cu`; `test_wex_nr3_gpu` (case 4, thread churn) fails on the old one |

The longer table of 2026-11-09 (WNR2, tiny fixtures, MSYS2 builds) is in section 9 of the [old guide](reports/colibri-integration-20261109.md).

## 9. Where the older material is

- WEX1, WEX2 and WNR2 integration, level by level, with the engine excerpts of that date, the generation and verification commands of that time and the deployment log of 2026-11-09/10: [reports/colibri-integration-20261109.md](reports/colibri-integration-20261109.md).
- The WNR2 encoder and its GPU checks: [archive/](../archive/README.md).
- The record of the WNR2 period: [reports/wnr2-history-20261110.md](reports/wnr2-history-20261110.md).

## 10. Reading a WNR4 container

*Added 2026-12-04.* A container with WNR4 records (codec 8, kinds MX, NV, GG and I4: [WNR4-SPEC.md](WNR4-SPEC.md), and [WEX4-SPEC.md](WEX4-SPEC.md) section 7.3) is made with the packers `wex4/wnr4mx.py` (MX, NV), `wex4/wnr4gg.py` (GG) and `wex4/wnr4i4.py` (I4) from a RAW WEX4 container, and checked with `wex4_verify` or `wex4.py verify` as in section 3. A file with MX or NV records sets `required_features` bit 2; a file written before that bit existed is a pre-bit file (WEX4-SPEC section 7.3.1). `c/wex4.h` refuses one by default, and so do `wex4_verify`, `wex4/wex4.py` and the Go and Rust readers, until `wex4/wex4_restamp.py` has re-stamped it. The engine store `c/qwen38_wex.h` opens a pre-bit MX file in legacy mode instead: it sets the switch `WEX4_LEGACY_WNR4_EXPERT` of `c/wex4.h` and logs "pre-bit WNR4 container". `libwex` checks the index with code of its own (`libwex/src/wex_store.c`), which does not test bit 2; no test of this repository runs a pre-bit file through it. Whatever reads it must check the SHA-256 of a codec-8 record at its first read (WEX4-SPEC sections 7.3 and 8.2): the verbatim slices of a GG record are in no tile hash.

Three ways to read one with what this repository holds:

1. **`libwex`, through its colibri adapter.** [libwex/](../libwex/README.md) opens a WEX4 file behind one handle (root pin, first-read SHA-256, async reads, compressed-RAM cache) and decodes RAW, WBP1, WNR3 and every WNR4 kind on the CPU, and on the GPU through its optional `libwex_cuda` backend, which carries the decoders of `wnr4/` for all four kinds. [libwex/adapters/colibri](../libwex/adapters/colibri/README.md) maps the `COLI_WEX_*` variables onto it: an engine copies three headers and needs neither `wex_decode.c`, `wex4.h` nor the `wnr4/` headers. `libwex` numbers its in-memory entry kinds its own way, not as `c/wex_format.h` does ([CHANGELOG.md](../CHANGELOG.md), 2026-11-28); keep the two apart.
2. **`wnr4/` with its ABI-6 bridge.** [wnr4/](../wnr4/README.md) holds the header-only C99 decoders of the four kinds, their CUDA decoders and the helper prototype `wnr4/tools/wnr4_cuda_bridge.cu` (`wnr4_cuda_abi()` = 6; `wnr4_cuda_register_model`, `wnr4_cuda_decode_batch`, and the `wnr4_cuda_gg_*` and `wnr4_cuda_i4_*` entry points). An engine with a store of its own opens the file with `c/wex4.h`, reads a record's extent from the index, checks its SHA-256 at the first read, and passes the bytes, the owner and the geometry taken from the record's tensors (WEX4-SPEC sections 5.5 and 7.3) to these decoders. That bridge is not the helper `kaira_wex_cuda.dll` of section 1: it has its own entry points and ABI number.
3. **The engine stores in `c/`.** Since the `c/` sync of 2026-12-04 ([reports/c-mirror-sync-20261204.md](reports/c-mirror-sync-20261204.md)) `c/` carries the engine tree's read path of codec 8: `c/wex_decode.c` and `c/wex_decode.h` (CPU decode of kinds MX, I4 and GG and the loader of helper bits 64 to 1024), the helper `c/tools/wex_cuda_bridge.cu`, the stores `c/qwen38_wex.h` (MX and I4), `c/glm53_wex.h` and `c/inkling2/inkling_wex.h` (I4), and the six `wnr4/` headers they include, as copies under `c/third_party/wnr4/` (`wnr4/` stays the canonical copy). `c/tests/test_wex_wnr4.c` checks the WNR4-MX read path on the CPU, with no model and no GPU.

The maintainer's engine tree reads codec 8 in four engines (WEX4-SPEC section 13.2): the V4 engine (kind MX, helper bit 64), the qwen38 engine (MX with bit 64, I4 with bit 128), the glm53 engine and the inkling2 engine (I4, bit 128). The glm53 engine hashes records only when `COLI_WEX_VERIFY` is on (any value whose first character is not `0`, so `01` leaves it off), and then hashes every read, not the first one alone; a mismatch ends the process. A pinned `COLI_WEX_ROOT` checks the header and the index at open but does not turn the per-record check on (section 5). For kinds MX and NV the engine helper decodes a batch of one `G` through the v2 direct launch and a CUDA graph, with `COLI_WEX_CUDAGRAPH=0` to turn the graph off ([WNR4-SPEC.md](WNR4-SPEC.md) section 8). What runs in production: [STATUS.md](../STATUS.md).
