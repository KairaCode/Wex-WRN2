<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/wex-logo-dark.svg">
    <img alt="WEX" src="assets/wex-logo-light.svg" width="380">
  </picture>
</p>

<h3 align="center">Lossless NVMe-aligned expert containers (WEX4) &amp; 32-lane GPU rANS codecs (WNR4) for large MoE models</h3>

<p align="center">
  <a href="https://github.com/KairaCode/Wex-WRN2/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/KairaCode/Wex-WRN2/actions/workflows/ci.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue.svg"></a>
  <a href="docs/WEX4-SPEC.md"><img alt="Format: WEX4 v4.0" src="https://img.shields.io/badge/container-WEX4%20v4.0-1baf7a.svg"></a>
  <a href="docs/WNR4-SPEC.md"><img alt="Codec: WNR4" src="https://img.shields.io/badge/codec-WNR4%20(MX%20%C2%B7%20NV%20%C2%B7%20GG%20%C2%B7%20I4)-2a78d6.svg"></a>
  <a href="wex4/vectors/README.md"><img alt="Conformance: 159 vectors" src="https://img.shields.io/badge/conformance-159%20vectors-eb6834.svg"></a>
  <a href="https://huggingface.co/KairaCode/Kaira-WEX4-Experts"><img alt="Hugging Face Experts" src="https://img.shields.io/badge/Hugging%20Face-WEX4%20Experts-ffd21e.svg"></a>
</p>

<p align="center">
  <a href="#in-plain-words">Overview</a> ·
  <a href="#format-family">Formats &amp; Codecs</a> ·
  <a href="#results-at-a-glance">Benchmarks &amp; Charts</a> ·
  <a href="#what-runs-today">What Runs Today</a> ·
  <a href="#try-it-in-ten-minutes">Quickstart</a> ·
  <a href="#documentation">Specs &amp; Docs</a> ·
  <a href="libwex/README.md">libwex SDK</a> ·
  <a href="#in-breve-italiano">Italiano</a>
</p>

# WEX

WEX is a **lossless** file format and GPU codec family for streaming the routed expert blocks of giant Mixture-of-Experts (MoE) AI models (`125B–321B+`) straight from NVMe into VRAM in one 4 KiB-aligned unbuffered read. **WEX never quantizes, rounds, or prunes weights: unpacking gives back the exact weights that were stored.**

| Capability | Headline result (RTX 5090 `sm_120` unless noted; each from the linked run) | Reference |
|---|---|---|
| **Lossless compression** | stored / raw 4-bit experts: `WNR4-I4` **0.784** (Qwen3.8 INT4-g64, `G=32`) and **0.8363** of decoded (GLM-5.3 321B, **-34.8 GB** vs the safetensors); `WNR4-MX` **0.851** of decoded (V4.1) and **0.8777** of decoded (Qwen3.8 MXFP4, `G=32`) | [sizes chart](#results-at-a-glance) · [BENCHMARKS](docs/BENCHMARKS.md) |
| **Blackwell GPU decode** | **366.5 GB/s** `WNR4-MX` `G=32` `pb=5` (v2 decoder, 64 real Qwen3.8 records, `0.085 ms` for one) · **347.0 GB/s** `WNR4-I4` `G=32` (`0.027 ms` for one record at `G=4`), kernel only; 0 register spills reported; v2 bit-exact on `sm_61`/`sm_86`/`sm_120` | [wnr4-decode chart](#results-at-a-glance) · [libwex-wnr4-20261202](research/libwex-wnr4-20261202/README.md) · [wnr4-gpu-rerun-20261127](research/wnr4-gpu-rerun-20261127/README.md) |
| **`libwex` C99 SDK & I/O** | **9,401 MiB/s** single-NVMe OVERLAPPED (`+23.7%`) · **64.04 GB/s** pinned-L2 GPU decode · **-20.9%** cold NVMe + SHA-256 latency | [libwex/README.md](libwex/README.md) · [libwex-l2 chart](#results-at-a-glance) |
| **End-to-end inference** (engine changes measured on a WEX4 container; reported by the maintainer, no tracked log) | Qwen3.8 125B on its `WNR4-MX` `G=32` file: **163.27 tok/s** sampled (`temp=0.6, top_p=0.95`, GPU sampler + CUDA MTP), **+70.4%** vs the `MTP=0` run with the CPU sampler (`95.84`; the sampled MTP run is reported "100% lossless" and the GPU sampler "199/199 on GPU, 0 fallbacks", with no tracked log) / **151.99 tok/s** greedy, reported bit-exact. GLM-5.3 321B, WEX4 vs safetensors on one PCIe 3.0 drive: warmstart **17.8 -> 15.2 s** (`-14.6%`), cold decode **69.7 -> 33.7 s** (**2.07x**) | [e2e chart](#results-at-a-glance) · [e2e-wnr4-20261203](research/e2e-wnr4-20261203/README.md) |
| **Integrity & implementations** | **SHA-256** per record &amp; index + **32-bit** per-tile hash · **159** conformance vectors · independent **C, Python, Go &amp; Rust** readers | [WEX4-SPEC](docs/WEX4-SPEC.md) · [WNR4-SPEC](docs/WNR4-SPEC.md) |

## In plain words

A Mixture-of-Experts model is split into hundreds of small blocks of weights called *experts*, and only a few of them work on each word. When the model is too big for the computer's memory, the program keeps some experts in memory and reads the others from the SSD the moment they are needed. A WEX file is where those experts are kept, laid out so that each one comes off the disk in a single read.

**Think of a ZIP file.** When you zip a document and unzip it later, you get the same document back, every letter in place; the ZIP was only a smaller way to keep it. WEX works the same way for expert weights:

- **WEX4** is the file layout: one slot per expert, and a fingerprint (SHA-256) of every slot. An uncompressed ("RAW") slot holds the expert's original bytes, unchanged.
- **WNR3 / WNR4** are optional lossless codecs inside it, like ZIP: they make a 4-bit expert smaller (**0.851** of the decoded bytes for DeepSeek V4.1 REAP-192 in WNR4-MX, **0.8777** in WNR4-MX `G=32` for Qwen3.8-Flash-Next MXFP4, **0.8363** of decoded / **-34.8 GB** vs the safetensors for GLM-5.3-Flash-Uncensored 321B INT4-g64 in WNR4-I4, and **0.784** at `G=32` / **0.794** at `G=4` for Qwen3.8-Flash-Next INT4-g64 in WNR4-I4), and unpacking gives back the same weights. In one optional mode, *canonical zero*, a zero written as "-0" comes back written as "+0": the same number, like writing 0 or -0 on paper (details below).

**Where precision is lost: before WEX.** To *quantize* is to round numbers to fewer bits so that they take less space; the rounding cannot be undone. The published expert files hold quantized weights: MXFP4, NVFP4, int4-g64, and GGUF quantizations (`UD-Q4_K_XL`, `Q6_K`, a 2-bit `IQ1_M`). Turning a model's 16-bit or 8-bit weights into such numbers is a quantization, and it does lose some precision, but it happens before WEX: DeepSeek publishes the experts of DeepSeek V4.1 in MXFP4, the Qwen3.8-Flash-Next MXFP4 experts used here were quantized by AMD with AMD-Quark, and NVIDIA publishes Nemotron 3.5 Super VL in NVFP4. The DeepSeek V4.1 model used here is also pruned by a third party (REAP-192: 192 of the 384 experts of each layer kept), which is lossy too. For the int4-g64 exports and several GGUF files, who made the lossy step is not stated ([published-containers-20261204](docs/reports/published-containers-20261204.md)). WEX then stores those weights as they are.

| Step | Lossy? | Done by |
|---|---|---|
| quantizing the weights to MXFP4 or NVFP4 | yes | before WEX: the model's publisher (DeepSeek, NVIDIA, Thinking Machines for Inkling-2-Mini) or a third party (AMD for Qwen3.8-Flash-Next) |
| quantizing to a GGUF type (`UD-Q4_K_XL`, `Q6_K`, `IQ1_M`) or exporting to int4-g64 | yes | before WEX: whoever made the GGUF or the export; for the published int4-g64 exports and the published GGUF files the model card does not say who |
| pruning experts (REAP), when used | yes | before WEX: a third party |
| storing in a WEX4 file, RAW records | no: the same bytes | this repository |
| WNR3 / WNR4 compression of an MXFP4, NVFP4, int4-g64 or GGUF expert | no: the same bytes, or with canonical zero the same numbers (see below) | this repository |
| WBP1 compression of a BF16, FP8, F32 or integer tensor | no: the same bytes | this repository |

The published files are on Hugging Face, with a table of who made each lossy step: [KairaCode/Kaira-WEX4-Experts](https://huggingface.co/KairaCode/Kaira-WEX4-Experts); the list as read on 2026-12-04, with that table summarised: [published-containers-20261204](docs/reports/published-containers-20261204.md). The Sage-S2.1-Flash files that this page described until 2026-12-03 (requantized by us, published 2026-11-18) are no longer in the list.

## Is this a quantization? No.

- **Does WEX reduce the precision of the weights?** No. Quantization rounds every weight to a number with fewer bits, so the numbers change. WEX rounds nothing: unpack a stored expert and you have the weights that were put in.
- **Then why is a WNR3 record smaller?** For the same reason a ZIP is smaller. In real weights some 4-bit values occur much more often than others; WNR3 gives the common ones short codes and the rare ones long codes. It uses a table that says how common each value usually is; if the table guesses wrong, the record only gets bigger, never different. Nothing is generated or predicted by an AI (the method is context-modelled rANS entropy coding, and the table is a count table, not a neural network). A record that would not get smaller is stored uncompressed ([WEX4-SPEC](docs/WEX4-SPEC.md) section 5.2).
- **What does "value-exact, not byte-exact" mean?** In 4-bit floating point, zero can be written two ways, +0 and -0, and both are the same number. With *canonical zero*, WNR3 writes every -0 as +0, which saves space (0.8545 of raw instead of 0.8818 on 40 held-out DeepSeek V4.1 experts, [WNR3-VERIFY](docs/reports/WNR3-VERIFY.md)). Every weight unpacks to the same number; only the way some zeros are written differs from the source. On DeepSeek V4.1 the model's output scores were exactly the same as with a byte-exact file, on 7 prompts of 64 tokens ([WNR3-PRODUCTION](docs/reports/WNR3-PRODUCTION-20261110.md)). Without canonical zero, WNR3 is byte-exact.
- **The codec table below has a row that says "lossy".** That row, palette3 (codec 2), is an old experiment, never used in production. No file uses it and it is not part of WEX4: WEX4 allows codecs 0 (RAW), 5 (WNR3, byte-exact or value-exact with canonical zero), 6 (WBP1) and 8 (WNR4, lossless; byte-exact, or value-exact with canonical zero on MXFP4), all lossless.
- **What do the words mean?** *Lossless*: unpacking gives back exactly what was packed. *Byte-exact*: every byte is the same, and a byte-by-byte comparison finds zero differences. *Value-exact*: every weight unpacks to the same number; only the way zero is written may differ. *SHA-256 per record*: each stored expert has a fingerprint in the file's table of contents; if even one bit of the stored data changes, the fingerprint no longer matches, so a damaged file is caught (this proves the file is intact, not that unpacking is exact). *Root*: one fingerprint for the whole file. *Content digest*: one fingerprint of all the unpacked weights, the same for two files that unpack to the same weights, compressed or not.

## Check it yourself

Each command answers a different question:

```sh
sha256sum FILE.wex                           # is my download intact? compare with the SHA-256 the download page lists
gcc -O2 -fopenmp c/tools/wex4_verify.c -o wex4_verify
./wex4_verify FILE.wex                       # is every stored record undamaged? hashes, does not unpack; prints the root
bash scripts/check_all.sh                    # builds the helper library wex4/out/wex4_tools.dll (named .dll on every system)
python -I wex4/wex4.py verify FILE.wex --dll wex4/out/wex4_tools.dll                  # unpacks every record; prints the content digest
python -I wex4/wex4_convert.py check IN.wex4 SRC.safetensors ... --dll wex4/out/wex4_tools.dll   # compares WEX4 tensors byte-for-byte with upstream safetensors
python -I wex4/wex4_convert.py unpack IN.wex4 OUT_DIR --dll wex4/out/wex4_tools.dll   # a packed checkpoint: rebuilds every safetensors file, checked against its recorded SHA-256
python -I c/tools/repack_q38_mxfp4_wex.py --verify FILE.wex                           # an older WEX1 file with a .manifest.json: re-hashes every layer (needs numpy)
```

Two files that hold the same tensors give the same content digest, whether their records are RAW, WNR3, or WNR4: run `wex4.py verify` on a RAW file and on its compressed copy, and equal digests mean every expert unpacked to exactly the same bytes. To compare a WEX4 file directly against the upstream safetensors it was built from, run `wex4/wex4_convert.py check` (or `libwex/cli/wex_cli.py verify` for streaming SHA-256 verification). A program that pins the root (`COLI_WEX_ROOT`) refuses any other file and checks each record's SHA-256 the first time it reads it.

## About this repository

The repository slug says `Wex-WRN2` for historical reasons; the codec is spelled **WNR2** in every constant, file and page.

Short summaries of this page in other languages, each dated, with this page as the reference: [Italiano](#in-breve-italiano) (at the end of this page), [Español](docs/i18n/README.es.md), [Français](docs/i18n/README.fr.md), [Deutsch](docs/i18n/README.de.md), [简体中文](docs/i18n/README.zh-CN.md).

**Status** (a dated summary of [STATUS.md](STATUS.md), 2026-12-04). WEX4 (format version 4.0) with WNR3 (codec 5) and WNR4 (codec 8) is in production on one machine: DeepSeek V4.1 REAP-192 reads a WEX4+WNR4-MX file in both of its profiles, Qwen3.8-Flash-Next 125B-A6B MXFP4 a WEX4+WNR4-MX file (`G=32`, `pb=5`) since 2026-12-03, and GLM-5.3-Flash-Uncensored 321B-A15B a WEX4+WNR4-I4 file since 2026-12-03; a profile for Qwen3.8-Flash-Next INT4-g64 on WNR4-I4 is installed and not the active one. Two committed profiles read WEX4 files of RAW records: `cybertiel-35b-wex` (the active profile on 2026-11-29, qwen36 engine), the routed experts of a Cyber-Tiel-Coder-35B-A3B GGUF in 10,496 RAW records, and `qwen38`, the Qwen3.8 MXFP4 RAW file of 2026-11-11. Proposals for a later revision of the format, and what became of them: [docs/WEX41-STATUS.md](docs/WEX41-STATUS.md). The code here is the reference implementation and the research behind it: research-grade and Windows-first (CI also runs the CPU checks on Linux and macOS), one maintainer, no packages, no release yet, and no stability promise for the tools' command lines; the specifications are the stable part.

## What WEX is

Some Mixture-of-Experts (MoE) models do not fit in the machine's memory: DeepSeek V4.1 REAP-192 has 7,680 routed experts of 18.8 MB each. The engine keeps some experts resident and reads the others from NVMe when the router picks them. A WEX file is laid out for that read: every record starts on a 4096-byte boundary, is a multiple of 4096 bytes long, and is fetched with one unbuffered read. A record holds one expert's slab exactly as the checkpoint stores it (MXFP4: 4-bit FP4 weights plus one E8M0 scale byte per 32 weights; or NVFP4, int4-g64 codes with their group scales, or the expert's slices of a GGUF tensor), either as it is (a RAW record) or as a lossless rANS coding of it, which the CUDA helper decodes straight into VRAM: WNR3 (codec 5; with canonical zero 0.854 of the raw size over the whole DeepSeek V4.1 container) or WNR4 (codec 8; 0.851 of the decoded bytes for the same V4.1 experts in WNR4-MX, 0.8777 for Qwen3.8 MXFP4 at `G=32`, 0.8363 for GLM-5.3 INT4-g64 in WNR4-I4). Other tensors (BF16, FP8, F32, integers) can be stored RAW or in WBP1 (codec 6). The current container, WEX4, wraps the same records in a SHA-256-hashed header page and index: 32 bytes, the root, identify the whole file, and the DeepSeek engine, with the root pinned, checks each record against it the first time it reads it. WEX was developed for builds of the [colibri](https://github.com/JustVugg/colibri) C engine. The engine-side format code is in `c/`: since its sync of 2026-12-04 also the WNR4 read path and the WEX4 stores of the qwen38, glm53 and inkling2 engines; the V4 engine's loader (`deepseek_v4.c`) is not, and is shown as patches in `integration/` ([c-mirror-sync-20261204](docs/reports/c-mirror-sync-20261204.md)). Its integration into colibri is in progress. How the pieces fit together, and what is not in this repository: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Why not safetensors or GGUF

They are general checkpoint formats; WEX is built for one access pattern: fetching one routed expert from NVMe, many times a second, while the model generates. What that changes ([WEX4-SPEC](docs/WEX4-SPEC.md), sections 1.2 and 8):

| Need | safetensors / GGUF | WEX4 |
|---|---|---|
| one read per expert | an expert is several tensors (the weights and scales of three matrices) at offsets that are not page-aligned: safetensors aligns its header to 8 bytes, GGUF its tensor data to 32 bytes by default | the whole expert is one record, 4096-aligned and a multiple of 4096 bytes: one unbuffered read |
| detect a damaged or swapped file | no checksum: a flipped bit in a weight loads silently | SHA-256 of every record and blob, of the index and of the header page; 32 bytes, the root, identify the whole file |
| fewer bytes per read | no entropy coding | lossless WNR3 and WNR4 records: 0.854 (WNR3-CZ) and 0.851 (WNR4-MX) of raw over the whole DeepSeek V4.1 container |
| move a 123 GB production file to the new layout | rewrite it | `upgrade` and `downgrade` in place: one page rewritten, 6.7 MB appended, records untouched |
| a small parser for untrusted files | safetensors: up to 100 MB of JSON | fixed-size binary rows, every count capped, validated in place with no JSON parser |

What they do better: they are public standards with many readers, and a tensor can be memory-mapped and used in place (in WEX4 only RAW records can).

## Format family

Two things are numbered separately. The **container** version (WEX1 to WEX4) is the file layout. The **record codec** (0 to 6, and 8 for WNR4; 7 is reserved) is how one record is coded. "A WNR3 container" means a WEX3 or WEX4 file whose records use codec 5; "a WNR4 container" means a WEX4 file whose records use codec 8.

| Container | Magic (u32 LE), version | What it adds | Header flags | Record codecs | Status (2026-12-04; live page: [STATUS.md](STATUS.md)) | Specified in | Implemented in |
|---|---|---|---|---|---|---|---|
| **WEX1** | `0x57455831`, 1 | a 4096-byte header page with the 40-byte `WexHeader`, one 72-byte `WexEntry` per (layer, expert), raw aligned records | must be 0 | 0 | no production file left: the V4.1 file was deleted on 2026-11-10 and the Qwen3.8 files were upgraded in place to WEX4. Still the input of `build_nr3.py` and of `upgrade` | `c/wex_format.h`; [WNR2-REFERENCE](docs/WNR2-REFERENCE.md) | `c/wex_format.h`, `c/expert_store_wex.c`, `c/qwen38_wex.h`; writers `c/tools/repack_v4_wex.py`, `c/tools/repack_q38_mxfp4_wex.py`; checker `scripts/verify_wex1.py` |
| **WEX2** | `0x57455832`, 2 | E8M0 scales packed in tiles of 256 values; weights unchanged | 1 only | 0, 1 | written and tested; measured on 2 experts on 2026-10-18, never built for a whole model | [wex2-scale-tiles](docs/reports/wex2-scale-tiles-20261018.it.md) (Italian) | `c/wex_format.h`; writer `repack_v4_wex.py --format-version 2` |
| **WEX3** | `0x57455833`, 3 | coded records, aliased records (flag 4), one WNM2 model found through the `WNMD` descriptor at header byte 64 | any of 1, 2, 4, 8, 16, 32, 64; 32 excludes 4, 8 and 16; 64 needs 32 | 0 to 5 | read path kept; no production file left (the V4.1 WNR3 file became WEX4 in place, `downgrade` gives it back) | [WNR2-REFERENCE](docs/WNR2-REFERENCE.md); [WNR3-SPEC](docs/WNR3-SPEC.md) section 2 | `c/wex_format.h`, `c/wex_decode.c`, `c/wex_cuda.cuh`; writers `repack_v4_wex.py` (codecs 1 to 3), `archive/nr2/build_nr2_full.py` (4), `c/tools/build_nr3.py` (5) |
| **WEX4** | `0x57455834`, 4.0 | a SHA-256-hashed header page and index (blob, record and tensor tables, names, metadata), a SHA-256 per record and blob, exact tiling of the file, any tensor and dtype, in-place upgrade and downgrade of WEX1 and WEX3/WNR3 files | `required_features` bit 0 (`0x1`) VALUE_EXACT, bit 2 (`0x4`) WNR4_EXPERT (for EXPERT codec-8 records; opt-in `WEX4_LEGACY_WNR4_EXPERT` for pre-bit files); `optional_features` bit 0 ST_SOURCES (safetensors sources), bit 1 GGUF_SOURCES (GGUF sources, with one blob of kind 32 per GGUF part) | 0, 5, 6, 8 | **in production** (RAW, WNR3, and WNR4 containers) | [WEX4-SPEC](docs/WEX4-SPEC.md) | reader `c/wex4.h`; `c/qwen38_wex.h`; the DeepSeek loader is in the engine build and shown here as patches in `integration/`; reference `wex4/wex4.py`; converter `wex4/wex4_convert.py`; Go & Rust readers in `impl/`. Not read by `c/expert_store_wex.c` |

| Id | Record codec | Magic on disk | WEX3 header flag | Payload | Lossless | Check inside the record | Decoders | Status |
|---|---|---|---|---|---|---|---|---|
| 0 | RAW | none | none | the slab or tensor part as stored, zero-padded to 4096 | identity | none; a WEX4 index holds its SHA-256 | none needed | fallback inside coded containers (a record that would not get smaller); whole RAW containers in two committed profiles: the Cyber-Tiel-Coder GGUF experts of the active profile `cybertiel-35b-wex` and the Qwen3.8 MXFP4 RAW file of `qwen38` ([STATUS.md](STATUS.md)) |
| 1 | scale tiles | `WCS1` | 1 | scales in tiles; weights raw | yes | structure | CPU | never built for a whole model |
| 2 | palette3 | `WCP3` | 2 | 3-bit palette weights, scale tiles | **no, lossy** | structure | CPU | never used in production |
| 3 | WNR1 | `WNR1` | 8 | rANS with the CDF inside each record | yes | structure | CPU, CUDA | retired |
| 4 | WNR2 | `WNR2` | 16 | rANS with the container's WNM2 model: 567 contexts per matrix, 14-bit CDFs, u16 stream lengths | yes | structure only: 1.8-1.9% of random bit flips accepted | CPU, CUDA (helper feature 4) | superseded on 2026-11-10; decoder kept |
| 5 | WNR3 | `WNR3` | 32, plus 64 for canonical zero | the WNR2 skeleton plus ceil form, rule-g anchors, optional canonical zero (FP4 -0 stored as +0) and the record's owner | yes; with canonical zero value-exact, not byte-exact | 23-bit MurmurHash3 per stream, owner | CPU, CUDA (helper feature 16) | built and published (V4.1, canonical zero); no committed engine profile names it since 2026-11-28 |
| 6 | WBP1, WEX4 only | `WBP1` | not applicable | byte-plane order-0 rANS for FP8, BF16, F32 and integers | yes | hash per stream or chunk, owner | CPU | written and fuzzed; no production file, no engine loader |
| 8 | WNR4, WEX4 only | `WNR4` | not applicable | tiles of 32 rANS lanes that share one 16-bit word stream, with the container's WNM4 model (blob kind 3); kinds MX (MXFP4), NV (NVFP4), GG (the Q2_0 and IQ4_NL slices of a GGUF routed-expert record; its other slices verbatim) and I4 (int4-g64 experts: the codes, and the group scales as indices into the lattice of an FP8 block-scaled source) | yes; byte-exact (or canonical zero on V4.1 MXFP4) | 32-bit hash per tile, checked end states and word count, owner, model id; the verbatim slices of a GG record: none (only the record's SHA-256 in the WEX4 index, checked at its first read) | CPU, CUDA | **production** (V4.1 MXFP4, Qwen3.8 MXFP4 `G=32`, GLM-5.3 321B INT4-g64; a Qwen3.8 INT4-g64 profile installed, not the active one; [WNR4-SPEC](docs/WNR4-SPEC.md)) |

Container magics are little-endian integers, so a WEX4 file starts with the bytes `34 58 45 57`; record magics read forward. The WNM2 model is a 59,408-byte table of CDFs built from symbol counts; no neural network is involved, although the constants say `NEURAL_RANS` ([WNR2-REFERENCE](docs/WNR2-REFERENCE.md)). The CUDA helper `kaira_wex_cuda.dll` (source `c/tools/wex_cuda_bridge.cu`) reports feature bits 1 decode into VRAM, 2 host register, 4 WNR2, 8 batched decode into VRAM, 16 WNR3, 32 batched decode into host memory, 64 WNR4 kinds MX and NV, 128 WNR4-I4, 256 batched decode into caller-owned host scratch (`wex_cuda_decode_batch_to_host_scratch`), 512 WNR4-GG and 1024 WNR4-I4 decoded into VRAM. Bits 64, 128, 512 and 1024 came from the maintainer's engine tree, and no engine calls 512 or 1024; bit 256 was written in both trees. This repository's bridge returned 319 (bits 1 to 32 and 256) before the `c/` sync of 2026-12-04, and returns 2047 (every bit from 1 to 1024) since ([c-mirror-sync-20261204](docs/reports/c-mirror-sync-20261204.md); [COLIBRI-INTEGRATION](docs/COLIBRI-INTEGRATION.md), section 1). Cells checked against `c/wex_format.h`, `c/wex4.h`, `c/wex_neural_rans.h` and `c/wex_palette.h`; the Status and Decoders cells of WEX2 and of codecs 1 to 3 come from [WNR2-REFERENCE](docs/WNR2-REFERENCE.md) and the integration guide and were not re-verified.

Codec 8, WNR4, is in production WEX4 containers for **DeepSeek V4.1 REAP-192** (MXFP4, `122.87 GB`, `0.851` of decoded, helper feature 64, re-stamped to `required_features` `0x5` on 2026-11-28), **Qwen3.8-Flash-Next 125B-A6B** MXFP4 (`G=32`, `pb=5`, `required_features` `0x4`, `56.33 GB`, `0.8777` of decoded, byte-exact, since 2026-12-03) and **GLM-5.3-Flash-Uncensored 321B-A15B** (INT4-g64 WNR4-I4, `146.60 GB`, `0.8363` of `175.31 GB` decoded, `wex4_verify` EXIT 0, since 2026-12-03). Built as well: Qwen3.8-Flash-Next INT4-g64 in WNR4-I4 (`53.96 GB`, `0.7936` of the RAW file at `G=4`, the file of an installed profile that is not the active one; `53.29 GB`, `0.7836` of the raw record bytes at `G=32`) and UD-IQ1_M in WNR4-GG (`33.38 GB`, `0.957`). Its row is checked against [WNR4-SPEC](docs/WNR4-SPEC.md) sections 1 to 7 and [WEX4-SPEC](docs/WEX4-SPEC.md) section 7.3.

## File layout

A WEX4 file in the "upgraded" layout: what `wex4_convert.py upgrade` leaves, and the form of the V4.1 WNR3-CZ file and of the Qwen3.8 RAW file, two earlier production files. All integers are little-endian and every extent starts on a 4096-byte boundary.

```text
offset 0             HEADER PAGE (4096 B)
                        0 magic 0x57455834      4 version_major = 4     6 version_minor
                        8 required_features    16 optional_features    24 file_bytes
                       32 index_offset         40 index_bytes
                       48 blob_count           52 record_count         56 tensor_count
                       60 num_layers           64 num_experts          68 max_decoded
                       72 names_bytes          80 meta_bytes           88 total_decoded
                       96 index_sha256 [32]   128 reserved, zero
                     4064 header_sha256 [32] = SHA-256 of bytes [0, 4064) = the ROOT
offset 4096          BLOB kind 1    WNM2 model, 59,408 B (files with WNR3 records)
                     BLOB kind 3    WNM4 model (files with WNR4 records: MX 59/291 KB, NV 6.5/7.0 MB, GG 37 KB, I4 197 KB)
                     BLOB kind 17   the old WEX1/WEX3 entry table, 72 B per (layer, expert) (upgraded files)
                     BLOB kind 18   any other range between the old header page and the first record (upgraded files)
                     BLOB kind 32   the bytes of one GGUF part before its tensor data, verbatim (GGUF containers, optional bit 1)
                     RECORD 0 .. record_count-1   stored_bytes each (a multiple of 4096), one read
                        codec 0 RAW    the MXFP4 / int4 / GGUF slab, zero-padded to 4096
                        codec 5 WNR3   32 B header (magic, model_id, SP, WP, Cw, Cs, anchor[3], flags, owner),
                                       u16 stream lengths, scale payload, weight payload, zero padding
                        codec 8 WNR4   64 B header (magic, model_id, owner, kind MX/NV/GG/I4, flags, G, anchors, ntiles, P),
                                       u32 tile offsets, [verbatim/base area], 32-lane interleaved rANS tiles, zero padding
                     BLOB kind 16   the old header page, 4096 B (what downgrade restores)
offset index_offset  INDEX (index_bytes = 64*blob_count + 72*record_count + 100*tensor_count
                            + names_bytes + meta_bytes)
                        blob table     64 B each: kind, id, offset, bytes, sha256
                        record table   72 B each: offset, stored_bytes, decoded_bytes, codec, flags, blob,
                                       owner, first_tensor, tensor_count, sha256
                        tensor table   96 B each: name_offset, name_bytes, dtype, rank, shape[8], record,
                                       record_count, offset, nbytes
                        name order (4 B per tensor), name pool, metadata
offset file_bytes    end of file: nothing may follow

hash tree:  ROOT -> index_sha256 -> sha256 of each record and blob -> per-stream (WNR3, 23-bit) or per-tile (WNR4, 32-bit) hash
```

Field names and offsets are those of [WEX4-SPEC](docs/WEX4-SPEC.md) sections 3 to 5 and of `wex4_parse_header` in `c/wex4.h`. Sizes of the real files, from the reports (the files were not opened for this page). The WNR4 production files: V4.1 WNR4-MX, 7,680 records and 122,872,295,424 B (built on 2026-11-24 and re-stamped on 2026-11-28: [wnr4-restamp-20261128](docs/reports/wnr4-restamp-20261128.md), [published-containers-20261204](docs/reports/published-containers-20261204.md)); of 2026-12-03, Qwen3.8 MXFP4 WNR4-MX `G=32`, 24,576 records, 147,456 tensors and 56,326,574,080 B, and GLM-5.3 WNR4-I4, 12,384 records, 74,304 tensors and 146,603,069,440 B ([research/e2e-wnr4-20261203](research/e2e-wnr4-20261203/README.md)); the reports do not say which writer made them, so their order of extents is not stated here. Historical (the upgraded files above): V4.1 WNR3-CZ has 7,680 WNR3 records, 46,080 tensors, an index of 6,712,992 B and 123,312,910,336 B in all; the Qwen3.8 RAW file has 24,576 RAW records, an index of 26,086,592 B, no model blob and 64,251,047,936 B in all. A file written from scratch (`wex4.py`, `wex4_convert.py pack`) puts the index right after the header page. WEX1 to WEX3 are the header page, the entry table and the records, with the WNM2 model before the table when the records are WNR2 or WNR3; an all-zero entry means that expert is served from the safetensors.

## Results at a glance

| Model | Result | Conditions | Report |
|---|---|---|---|
| DeepSeek V4.1 REAP-192 | WNR3 with canonical zero: 123,306,192,896 B, **0.854** of the raw WEX1 container and 0.949 of WNR2 | whole container, 7,680 records, built and read back 7,680 of 7,680; value-exact, not byte-exact | [WNR3-PRODUCTION](docs/reports/WNR3-PRODUCTION-20261110.md) |
| DeepSeek V4.1 REAP-192 | WNR3 accepted **0** wrong single-bit flips of 2,231,336 on the GPU and 0 of 3,000 on the CPU; WNR2 accepted 1.8-1.9% of random flips | GPU: every bit of chosen regions of 3 real records; CPU: random flips over a whole real record | [WNR3-VERIFY](docs/reports/WNR3-VERIFY.md) |
| DeepSeek V4.1 REAP-192, RTX 5090 | second drive: 2.02 -> **2.99 tok/s** (+49%), token ids and logits bit-identical | one pair, 7 prompts x 64 tokens; A is WEX1 on one drive, B is WNR2 on two drives split 38/62, so format and split are not isolated | [NOTE-5](research/wnr2-fastbench-20261109/NOTE-5-mirror-ab-20261110.md) |
| DeepSeek V4.1 REAP-192, RTX 5090 | WEX4 around the same records: +6,717,440 B, 2.077 against 2.070 tok/s (**+0.32%**, inside the run-to-run noise), same tokens and logits | one drive, 7 prompts x 64 tokens, 2 + 2 runs one after the other, not interleaved | [wex4-m3 RESULT](research/wex4-m3-20261111/RESULT.md) |
| Qwen3.8-Flash-Next MXFP4, RTX 5090 | WNR3 is **0.880** of WEX1 on disk but slower to read: 9.48 against 11.48 tok/s (258-token prompt), 5.27 against 7.18 (2k prompt). These containers keep RAW records | one run per arm, one drive, RAM 13 GB; no canonical zero (the export has no FP4 -0) | [QWEN38-MXFP4](docs/reports/QWEN38-MXFP4-20261111.md) |
| Qwen3.8-Flash-Next MXFP4 and NVFP4, DeepSeek V4.1 REAP-192 | WNR4 (codec 8) at G = 128: **0.8753** of raw against 0.8809 for WNR3 (Qwen3.8 MXFP4), **0.9238** against 0.9271 for WNR3-NV (Qwen3.8 NVFP4, byte-exact), **0.8488** against 0.8539 for WNR3 (V4.1); whole-model WEX4+WNR4 containers built at **122.87 GB** (V4.1, 0.851) and **56.85 GB** (Qwen3.8 MX, 0.886) | 2,048 held-out records per container, models trained on 256 others, every record decoded back and compared (V4.1 in the canonical-zero domain); CPU/CUDA decode wired in the DeepSeek engine tree (helper feature 64) | [wnr4-research](docs/reports/wnr4-research-20261121.md); [research/wnr4-20261121](research/wnr4-20261121/README.md) |
| the same, RTX 5090 (plus multi-arch `sm_61`/`sm_86`) | **WNR4 CUDA v2 decoder** on 64 real Qwen3.8 `G=32` `pb=5` records (of the test build of 2026-12-02, not the production file): **366.5 GB/s** (`b=64`), 1-record **0.085 ms**, bridge async2 **60.9–61.2 GB/s** (multi-arch `ALL OK`: `sm_61` GTX 1080 Ti `36.7 GB/s`, `sm_86` RTX 3070 `66.5 GB/s`, `sm_120` RTX 5090 `366.5 GB/s`); synthetic rerun V4.1 MX **364.8 GB/s**, NV **263.9 GB/s** (v1 real: 188–209 / 140–149 GB/s, WNR3 ref 91–105 GB/s) | kernel only: records resident in VRAM, L2 flushed, direct-argument launch; end to end: upload and decode on two streams; 64/64 real records bit-exact against CPU `wnr4_decode` | [libwex-wnr4-20261202](research/libwex-wnr4-20261202/README.md); [rerun of 2026-11-27](research/wnr4-gpu-rerun-20261127/README.md) |
| `libwex` Single-NVMe + Pinned L2, RTX 5090 | Single-NVMe raw OVERLAPPED **9,401 MiB/s** (`+23.7%`); Qwen3.8 Cold-NVMe + SHA-256 Verify `B=1` **2.939 ms** (`-20.9%`), Hot-L2Pin `B=64` GPU-E8M0 **57.15 GB/s** (`21,887 exp/s`); V4.1 REAP Cold Verify `B=1` **17.01 ms** (`-9.1%`), Hot-L2Pin `B=16` GPU-E8M0 **64.04 GB/s** (`3,406 exp/s`) | real WNR4-MX containers (`G=32`), persistent SHA-256 worker pool, fine-grained 512 KiB streaming verify, direct-argument CUDA v2 launch (0 spills, ABI v1 unchanged) | [libwex-wnr4-20261202](research/libwex-wnr4-20261202/README.md) |
| Lossless MoE graph accelerations (`#1–#4`) | `#1` multi-hop prefetch **79.6–83.1%** recall (**37.6–51.0%** NVMe misses hidden, `2.55–2.86 us/wave`); `#2` god-node + community eviction **-1.9% to -12.3%** misses vs LRU; `#3` clustered WEX4 layout **0 seeks**, **1.49x** wave read (`8,019 MiB/s`), **8.0x** fewer syscalls; `#4a` suffix-graph drafter **195–805 ns**, **1.97–10.02x** exact tok/fwd; `#4b` CUDA Graph `SetParams` **3.4–16.7x** lower 48-layer CPU dispatch | 100% lossless / bit-exact; `wex4/wex4_cluster_layout.py` verified by `check_all.sh`; CUDA Graph verified 64/64 bit-exact on real Qwen3.8 records | [moe-graph-accel-20261202](research/moe-graph-accel-20261202/README.md) |
| Qwen3.8-Flash-Next UD-IQ1_M (GGUF, 2-bit) | WNR4 kind GG on all 24,576 routed-expert records: 33,354,760,192 of 34,839,986,176 B, **0.9574** of RAW (container 33.38 vs 34.86 GB, 1.49 GB less); CUDA kernel **133.0 GB/s** whole-record (57.0 GB/s coded slices) at G = 32, batch 32 | G = 32, model trained on every 8th record (3,072); down slices (Q2_0, IQ4_NL) coded, IQ2 gate/up verbatim; every record verified identical on CPU; decoded by Go & Rust readers | [research/wnr4-gg-20261121](research/wnr4-gg-20261121/README.md) |
| Qwen3.8-Flash-Next 125B-A6B (WNR4-MX `G=32` `pb=5`, RTX 5090 `sm_120`) | Container: **56.33 GB**, **0.8777** of decoded, `required=0x4`, `0` RAW records, `24,576/24,576` byte-exact, `wex4_verify` EXIT 0. Engine changes measured on that container (not WEX against RAW): direct-to-VRAM warmstart (`8,832` experts) **1.91–2.32 s**; cold start-up `11.55 ->` **4.30–5.52 s** with a trunk cache (RSS `10.01 -> 5.62 GB`); prefill `960.6 ->` **1,100.0 tok/s**; sampled decode (`temp=0.6, top_p=0.95`) `95.84` (CPU sampler, `MTP=0`) `->` **122.18 tok/s** (in-kernel GPU sampler) `->` **163.27 tok/s** with CUDA MTP (`+70.4%` against the `95.84`; reported "100% lossless", and "199/199 on GPU, 0 fallbacks" for the GPU sampler, with no tracked log); greedy **138.23 / 151.99 tok/s**, reported bit-exact | 200-token `--serve` runs of the maintainer's `qwen38` engine (build not recorded), `U:` Gen4 + `C:` Gen5 mirror; reported by the maintainer without a tracked log, run count not recorded | [e2e-wnr4-20261203](research/e2e-wnr4-20261203/README.md) |
| GLM-5.3-Flash-Uncensored 321B-A15B (`WNR4-I4`, single NVMe Gen3) | All `12,384` INT4-g64 experts (`74,304` tensors) packed into **146.60 GB** (**0.8363** of `175.31 GB` decoded / **-34.8 GB** vs `181.37 GB` safetensors, `wex4_verify` 16T EXIT 0); WEX4 against the safetensors on one PCIe 3.0 drive: warmstart `17.8 ->` **15.2 s** (`-14.6%`), cold decode wall time `69.7 ->` **33.7 s** (**2.07x**; no token count) | single WEX4 v4.0 file (`glm53` engine, asynchronous overlapped Direct I/O, persistent 4 KiB-aligned scratch); greedy output reported bit-exact against the safetensors; engine figures reported without a tracked log | [e2e-wnr4-20261203](research/e2e-wnr4-20261203/README.md) |
| Qwen3.8-Flash-Next, int4-g64 export | WNR4 kind I4 on 256 held-out expert records: **0.78333** of raw at G = 32, against 0.8074 for zstd -19; every record byte-exact; CUDA kernel **347.0 GB/s** (0.146 ms 1-record, G = 32) / **344–347 GB/s** (0.077–0.079 ms, G = 16) / **341.1 GB/s** (0.046 ms, G = 8) / **339.9 GB/s** (0.027 ms, G = 4) at batch 32 ([rerun of 2026-11-27](research/wnr4-gpu-rerun-20261127/README.md)); end-to-end PCIe 5 upload + decode 70.3–72.0 GB/s async 2-in-flight (0.122 ms sync / 0.069 ms async 1-record at G = 4) reported by the maintainer, no tracked log | whole model (24,576 records) packs to **0.7936** of the RAW file (**53.96 GB**, G = 4 prod, **-14.03 GB**) and **0.7836** of the raw record bytes (**53.29 GB** container, G = 32 archive, **-14.70 GB** vs the 68.00 GB RAW file), both verified 24,576/24,576 byte-exact; live in the maintainer's `qwen38` engine (helper feature 128); decoded by Go &amp; Rust readers | [research/wnr4-i4-20261122](research/wnr4-i4-20261122/README.md) |

The V4.1 switch report's own reading of its numbers: on this machine the second drive is the lever, not the format.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/sizes-dark.png">
  <img alt="Bar chart: routed-expert bytes as published and in the containers. GLM-5.3-Flash-Uncensored 321B-A15B INT4-g64: raw decoded 175.3 GB (181.4 GB safetensors shards), WNR4-I4 146.6 GB (0.836 of raw, -34.8 GB vs shards). DeepSeek V4.1 REAP-192 MXFP4: original MXFP4 safetensors 144.4 GB, raw WEX1 144.4 GB, WNR2 129.9 GB (0.900), WNR3-CZ 123.3 GB (0.854), WNR4-MX 122.9 GB (0.851). Qwen3.8-Flash-Next MXFP4: original 64.2 GB, raw WEX4 64.3 GB, WNR3 56.5 GB (0.881), WNR4-MX (G=32 v2) 56.3 GB (0.878). Qwen3.8-Flash-Next INT4-g64: raw 68.0 GB, WNR4-I4 (G=4 prod) 54.0 GB (0.794), WNR4-I4 (G=32 archive) 53.3 GB (0.784). Qwen3.8-Flash-Next UD-IQ1_M (2-bit GGUF): raw 34.9 GB, WNR4-GG 33.4 GB (0.957)." src="assets/charts/sizes-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/codecs-dark.png">
  <img alt="Bar chart: real expert records per checkpoint, as published and stored by each codec. DeepSeek V4.1 Flash: original 150.4 MB, WNR4-MX 127.7 MB (-15.1%), WNR3 132.3 MB (-12.0%), brotli 138.7 MB (-7.8%), zstd 19 139.4 MB (-7.3%). Qwen3-235B: original 80.2 MB, WNR3 71.5 MB (-10.8%), brotli 71.8 MB (-10.5%). MiniMax-M2.1: original 60.2 MB, WNR3 53.3 MB (-11.4%), brotli 54.4 MB (-9.6%). Qwen3.8-Flash-Next INT4-g64: original 707.8 MB, WNR4-I4 554.4 MB (-21.7%), zstd 19 571.5 MB (-19.3%)." src="assets/charts/codecs-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/wnr4-decode-dark.png">
  <img alt="Two-panel chart: WNR4 GPU decode throughput and single-record latency on an RTX 5090 (CUDA 13.4, sm_120, kernel only). Left panel, peak GB/s: WNR4-MX v2 Qwen3.8 (G=32, real) 366.5 GB/s, WNR4-MX v2 V4.1 (G=32, synth) 364.8 GB/s, WNR4-I4 v2 Qwen3.8 (G=32, real) 347.0 GB/s, WNR4-I4 v2 Qwen3.8 (G=4, real) 339.9 GB/s, WNR4-NV v2 Qwen3.8 (G=32, synth) 263.9 GB/s, WNR4-MX v1 Qwen3.8 (real) 209 GB/s, WNR4-MX v1 V4.1 (real) 188 GB/s, WNR4-NV v1 Qwen3.8 (real) 149 GB/s, WNR4-GG Qwen3.8 whole (real) 133.0 GB/s, WNR3 V4.1 (ref, real) 105 GB/s, WNR3 Qwen3.8 (ref, real) 91 GB/s. Right panel, single-record latency by group size G: I4 v2 (real) 0.027 ms at G=4 to 0.290 ms at G=64; MX v2 (real G=32 / synth) 0.085 ms at G=32, 0.316 ms at G=128; NV v2 (synth) 0.140 ms at G=32, 0.517 ms at G=128; MX v1 (real) 0.19 ms to 1.44 ms; NV v1 (real) 0.25 ms to 1.79 ms; GG (real) 0.234 ms at G=32 to 0.872 ms at G=128." src="assets/charts/wnr4-decode-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/disk-latency-dark.png">
  <img alt="Five-panel chart: NVMe expert read latency (p50 and p99) and effective weight throughput on real DeepSeek V4.1 REAP-192 files. Same-drive U: (Gen4) A/B from research/disk-latency-safetensors-20261129/results.json (160 experts): QD1 p50/p99 drops from 3.88/4.32 ms (safetensors, 6 reads, 4.81 GB/s) and 3.53/3.97 ms (2 coalesced reads, 5.27 GB/s) to 3.25/4.38 ms (WEX4 RAW 1 read, 5.48 GB/s) and 2.78/3.97 ms (WEX4 WNR4 1 read, 6.37 GB/s effective; 7.71 GB/s effective at QD2-8 vs 6.56 GB/s raw ceiling). Multi-drive probe from research/wex-rd-20261112/m1-probe.log: C: Gen5 16 MiB QD1 1.98/3.00 ms, 2 MiB QD1 0.47/1.27 ms; C:+U: dual-NVMe mirror peaks at 15.35-15.45 GB/s." src="assets/charts/disk-latency-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/libwex-l2-dark.png">
  <img alt="Two-panel chart: libwex single-NVMe streaming and pinned L2 GPU decode on real WNR4-MX containers (RTX 5090, research/libwex-wnr4-20261202/results.json). Left panel, cold NVMe single-expert latency with SHA-256 verification ON: Qwen3.8 GPU-Dev drops from 3.71 to 2.94 ms (-20.9%), Host-Scr from 3.79 to 3.05 ms (-19.5%); V4.1 GPU-Dev drops from 18.71 to 17.01 ms (-9.1%), Host-Scr from 19.14 to 17.32 ms (-9.5%). Right panel, hot pinned-L2 GPU decoded throughput across batch sizes 1..64: V4.1 reaches 61.96 GB/s GPU-Dev and 64.04 GB/s GPU-E8M0 peak; Qwen3.8 reaches 55.89 GB/s GPU-Dev and 57.15 GB/s (21.9k experts/s) GPU-E8M0 peak." src="assets/charts/libwex-l2-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/e2e-20261203-dark.png">
  <img alt="Three-panel chart: end-to-end RTX 5090 inference with production WEX4 + WNR4 containers (research/e2e-wnr4-20261203/results.json). Top panel, Qwen3.8 125B-A6B (WNR4-MX v2 G=32) 200-token decode: top_p=1.0 old qsort 31.1 tok/s, greedy + CPU MTP 38.5 tok/s, sampled CPU 95.8 tok/s, GPU candidates to host 109.1 tok/s, greedy MTP=0 119.6 tok/s, in-kernel GPU RNG draw 122.2 tok/s (+27.5%), greedy + CUDA MTP pinned 138.2 tok/s (bit-exact), greedy + CUDA MTP VRAM 152.0 tok/s (bit-exact, 1.02 ms/MTP), sampled + CUDA MTP pinned mask_mix184 163.3 tok/s (+70.4%, 100% lossless). Bottom-left, Qwen3.8 cold startup: BF16 shards 11.55 s (10.0 GB RSS) vs Gen5 int8 cache 4.30 s (-63%, 5.6 GB RSS) and WEX4 warmstart 1.91 s (8,832 experts, 21.7 GiB). Bottom-right, GLM-5.3 321B-A15B on single Gen3 NVMe: warmstart 17.8 s safetensors vs 15.2 s WEX4 WNR4-I4 (-14.6%); cold decode 69.7 s vs 33.7 s (2.07x, bit-exact)." src="assets/charts/e2e-20261203-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/speed-dark.png">
  <img alt="Bar chart: tokens per second on an RTX 5090 (32 GB VRAM) with a Ryzen 9 7950X3D and 32 GB of DDR5-6200, Windows 11, engines built with gcc 16.2 and CUDA 13.4; drive U: is NVMe PCIe 4.0 (Gen4), C: NVMe PCIe 5.0 (Gen5), and U: + C: splits the expert reads 38/62. DeepSeek V4.1: raw WEX1 on U: 2.02, WNR2 on U: + C: 2.99, WEX4+WNR3 on U: + C: with sub-reads 3.84. Qwen3.8-Flash-Next, engine RAM budget 13 GB: FP8 experts on U: 4.39, MXFP4 WNR3 on U: 9.48, MXFP4 raw on U: 11.48, MXFP4 raw on U: + C: 12.45, MXFP4 WEX4 on U: + C: with arena and GPU-miss 19.00." src="assets/charts/speed-light.png" width="800">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/charts/tests-dark.png">
  <img alt="Bar charts: 159 conformance vectors (21 accepted, 138 refused, by error class) and up to 25 CI jobs on four platforms (Linux x86-64 12, Linux arm64 6, macOS arm64 5, Windows 2; path-filtered on PRs, full on main)." src="assets/charts/tests-light.png" width="800">
</picture>

Each chart names its source in its footnote. The speed chart was measured on one desktop (RTX 5090 32 GB, Ryzen 9 7950X3D, 32 GB DDR5-6200, Windows 11; drive U: NVMe PCIe 4.0, C: NVMe PCIe 5.0) and gives, per model, the RAM budget of the engine (16 GB for V4.1, 13 GB for Qwen3.8) and, per bar, the drive or drives the experts were read from ([docs/BENCHMARKS.md](docs/BENCHMARKS.md), "Machine"); the size and codec charts do not depend on the machine. `python scripts/make_charts.py` draws them again (matplotlib), in a light and a dark version. The "original" bars are the expert bytes of the published safetensors: `python -I scripts/expert_bytes.py REPO PROFILE` sums them from the shard headers on Hugging Face (two range requests per shard, no tensor data).

## What runs today

Summary of 2026-12-04; [STATUS.md](STATUS.md) is the page of record, with the profiles, the roots, the switches, the engine builds, what is published and what is switched off.

| Model (profile) | Container | Records | Bytes per copy | Drives / status | Integrity |
|---|---|---|---|---|---|
| Cyber-Tiel-Coder-35B-A3B, `UD-Q4_K_XL` GGUF with MTP (`cybertiel-35b-wex`, qwen36 engine, the active profile on 2026-11-29) | WEX4 of RAW records: the routed experts of the GGUF and its GGUF header blob (published) | 10,496 RAW | 20,033,175,552 | `COLI_WEX_WEIGHTS=62,38` with a mirror folder; the rest of the model comes from the GGUF | root `0aaecf24...` in the profile; `wex4_verify` passed (model card) |
| Qwen3.8-Flash-Next 125B-A6B MXFP4 (`qwen38`, ctx 262144, not the active profile) | WEX4 of RAW records, the file of 2026-11-11 (published) | 24,576 RAW | 64,251,047,936 | a primary and a mirror folder, reads split 25/75, `COLI_WEX_STRIPE=1` | root not pinned |
| DeepSeek V4.1 REAP-192 MXFP4 (`v41gpu`, ctx 1048576; `v41gpu-wnr4`, ctx 64000) | WEX4 + WNR4-MX (codec 8), `required_features` `0x5` since the re-stamp of 2026-11-28 | 7,680 (`0.851` of decoded) | 122,872,295,424 | U: with a full mirror on C:, reads split 38/62; helper feature 64. The WNR3-CZ file (123,312,910,336 B, `0.854`) is still published; no committed profile names it since 2026-11-28 | root `f98cddf3...` pinned in both profiles; SHA-256 of each record at its first read |
| Qwen3.8-Flash-Next 125B-A6B MXFP4 (`qwen38-wnr4`, ctx 524288) | WEX4 + WNR4-MX, `G=32`, `pb=5`, `required_features` `0x4`, since 2026-12-03 (not published) | 24,576 (`0.8777` of decoded, 0 RAW) | 56,326,574,080 | U: (PCIe 4.0) with a full mirror on C: (PCIe 5.0), reads split 35/65 | root `bf8616b3...`; `wex4_verify` EXIT 0, 24,576/24,576 byte-exact; the pin is reported by the maintainer, no tracked log; per-record first-read SHA-256 not set in any committed profile |
| GLM-5.3-Flash-Uncensored 321B-A15B INT4-g64 (`glm53-flash-uncensored`) | WEX4 + WNR4-I4 (codec 8, kind I4), since 2026-12-03 (not published) | 12,384 (`0.8363` of decoded, -34.8 GB vs the safetensors) | 146,603,069,440 | one PCIe 3.0 drive (E:), asynchronous overlapped Direct I/O | root `f588c919...`; `wex4_verify` EXIT 0; the pin is reported by the maintainer, no tracked log |
| Qwen3.8-Flash-Next INT4-g64 (`qwen38-int4g64`, installed 2026-11-26, not the active profile) | WEX4 + WNR4-I4, `G=4` (published) | 24,576 (`0.7936` of the RAW file) | 53,961,261,056 | helper feature 128; the `G=32` archive (53,294,047,232 B, `0.7836` of the raw record bytes) is no longer published | root `48931287...`, not pinned; 24,576/24,576 byte-exact |
| Qwen3.8-Flash-Next UD-IQ1_M, 2-bit GGUF (no profile) | WEX4 + WNR4-GG (codec 8, kind GG), built 2026-11-21 (not published) | 24,576 (`0.957` of the RAW file) | 33,377,181,696 | no profile reads a WNR4-GG container | 24,576/24,576 byte-exact |

Published files that are in no row above (the WNR3 and re-stamped `G=8` copies of the Qwen3.8 MXFP4 experts, DeepSeek V4 Flash 0731, Nemotron 3.5 Super VL, Inkling-2-Mini, two whole-GGUF containers and a GSQ IQ1_M WNR4-GG file): [STATUS.md](STATUS.md#published-not-in-this-table).

Every measurement table: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Format changes by date: [CHANGELOG.md](CHANGELOG.md).

## Try it in ten minutes

No GPU and no model are needed. Prerequisites: an x86-64 CPU with AVX2 (one test builds with `-march=haswell`) or a 64-bit ARM CPU (there that test builds the NEON kernel of the fast decoder instead), `bash`, a GNU `gcc` (on macOS see below) and Python 3 (standard library only).

- **Windows:** [MSYS2](https://www.msys2.org/) with the UCRT64 packages `mingw-w64-ucrt-x86_64-gcc`, `mingw-w64-ucrt-x86_64-libgomp` (two tests link with `-fopenmp`) and `mingw-w64-ucrt-x86_64-python` (or Git Bash with that `gcc` on `PATH`).
- **Linux:** `gcc` and `python3`, and `export PYTHON=python3`. Linux is checked by CI (ubuntu-24.04, on x86-64 and on ARM64); the maintainer's machines are Windows.
- **macOS:** Homebrew `gcc` (`brew install gcc`) and `python3`, then `export PYTHON=python3 CC=gcc-15` (the number is the major version Homebrew installed). The `gcc` command of Xcode is Apple clang, which has no OpenMP runtime, so the build scripts take the compiler from `CC` (default `gcc`). macOS is checked by CI on Apple silicon only (macos-15; the job takes the newest Homebrew GCC of the runner image, 15.3.0 on 2026-11-14). These steps were not run as written on a Mac: CI uses the Homebrew gcc already on the runner image, not a fresh `brew install gcc`. Apple clang works too, with the OpenMP runtime of Homebrew: `brew install libomp`, `P=$(brew --prefix libomp)`, then `export PYTHON=python3 CC=clang WEX_OPENMP="-Xclang -fopenmp -I$P/include -L$P/lib -lomp -Wno-unused-command-line-argument"` (`WEX_OPENMP` takes the place of `-fopenmp`, which Apple clang refuses). The `macos-clang` CI job runs that (Apple clang 17.0.0 and libomp 23.1.5 on 2026-11-15); it was not run on any other Mac. The speed of the fast decoder on the macOS runner, with Homebrew GCC and with Apple clang, is in [results](wex4/research/fast-cpu-decode/RESULTS.md), section "Streams per CPU, Apple silicon, Apple clang" (CI jobs started by hand). An Intel Mac was not tried.

From the repository root:

```sh
bash scripts/check_all.sh
bash libwex/scripts/test_libwex.sh    # optional: 6-suite C99 SDK + CLI/HTTP/IPC/MCP/pywex check
```

It runs the repository check, the eight standard-library tests (including `wex4/test_wex4_cluster_layout.py` and the `wnr4{mx,gg,i4}` tool tests), the WEX1-3 and WNR3 CPU check (format tests, `wex4_verify`, the encoder DLL, a WNR3 container built from `fixtures/v41-tiny`, and since 2026-12-04 the WNR4-MX read path of `c/wex_decode.c` in `c/tests/test_wex_wnr4.c` and the slot choice of `c/tests/test_v4_wex_crc_policy.c`), the WNR4 CPU tests (`scripts/build_wnr4_check.sh`: `test_wnr4.c`, `test_wnr4_gg.c` and `test_wnr4_i4.c`) and the WEX4 tests (reader, converters, 159 conformance vectors, mutation fuzzing in C and in Python), then the fast WNR3 decoder's own harness on 4 synthetic records (its SIMD build and its scalar build against the reference decoder). It is not every check of the repository: `bash libwex/scripts/test_libwex.sh`, the fuzz replay (`bash wex4/fuzz/run.sh --replay`, which also needs `g++`), the smoke run of `bench/wex_io.py`, the Go and the Rust reader, the sanitizer builds and the compile-only CUDA check (`bash scripts/build_cuda_check.sh`, which needs `nvcc`) are steps and jobs of CI of their own ([scripts/README.md](scripts/README.md)). The last line on success is `all checks passed`, exit code 0. The Python tests and the three C scripts run in parallel (`WEX_NO_PARALLEL=1` runs them one after the other); one run took 89.4 s on 2026-12-04 (Windows, an 8-core Ryzen 7 9700X with 16 logical CPUs, gcc 16.2.0, Python 3.14.10, other jobs running on the machine; [ci-coverage-checks-20261204](docs/reports/ci-coverage-checks-20261204.md)); the GPU is not used. Output goes to `out/cpu-check/` and `wex4/out/`, which git ignores. To look at a WEX4 file, upgrade a tiny container that the WEX4 tests left behind, and put it back:

```sh
python -I wex4/wex4_convert.py upgrade wex4/out/tiny_cz.wex      # WEX3 with WNR3 records -> WEX4, in place
python -I wex4/wex4.py verify wex4/out/tiny_cz.wex --dll wex4/out/wex4_tools.dll   # root, counts, every hash
python -I wex4/wex4_convert.py downgrade wex4/out/tiny_cz.wex    # the same bytes as before the upgrade
```

## Documentation

The index of every page, with its kind, language and state, is [docs/README.md](docs/README.md); the terms are in [docs/GLOSSARY.md](docs/GLOSSARY.md).

- **Integrate the formats into a colibri tree and run them:** [docs/COLIBRI-INTEGRATION.md](docs/COLIBRI-INTEGRATION.md) (section 10: three ways to read a WNR4 container today). `integration/` holds the engine, backend and host excerpts, the read-path patch for stock colibri at 561966ec (`upstream-561966ec-levelA.patch`: WEX1 and WNR2) and the three WEX4 loader patches. `integration\build\build_wex_windows.cmd` builds the CUDA helper and the checkers (MSVC and CUDA needed).
- **Implement a reader or a writer:** [docs/WEX4-SPEC.md](docs/WEX4-SPEC.md) for the container, [docs/WNR3-SPEC.md](docs/WNR3-SPEC.md) for WNR3 (codec 5), [docs/WNR4-SPEC.md](docs/WNR4-SPEC.md) for WNR4 (codec 8: kinds MX, NV, GG and I4), [docs/WNR2-REFERENCE.md](docs/WNR2-REFERENCE.md) for WEX1 to WEX3 and WNR2. Reference code: `c/wex4.h` and `wex4/wex4.py` (written independently of each other), `c/wex_format.h`, `c/wex_neural_rans.h`, `wnr4/`. Written from those pages alone, each with what they left open: the Go reader and writer, [impl/go-wex4/](impl/go-wex4/README.md), and the Rust reader, [impl/rust-wex4/](impl/rust-wex4/README.md) (both also decode WNR4: kinds GG and I4 written from the pages with the reference closed, kinds MX and NV added on 2026-11-27 together with the reference's own container code; each README says which).
- **Decode WNR3 on a GPU that is not NVIDIA:** today only the CUDA helper decodes on a GPU. [docs/WNR3-VULKAN.md](docs/WNR3-VULKAN.md) is the design note for a Vulkan compute decoder, with a prototype in `wex4/research/vulkan-decode/` that matches the CPU reference on a CPU Vulkan device (Mesa lavapipe) and on one GPU, an NVIDIA RTX 3070, where it decoded synthetic records of the size of a V4.1 expert in 1/20 of the time of the fast CPU decoder on all threads of the same desktop ([research/vulkan-gpu-20261115](research/vulkan-gpu-20261115/README.md)). On the same GPU, the prototype of before its driver fix gave other bytes than the reference for the WNR3 records with many ceil-form blocks among 32 made from real experts ([research/real-experts-20261115](research/real-experts-20261115/README.md)); the shader of today was not run on those records. On 2026-11-16 the shader of today gave the reference's bytes on that GPU for every record of the published DeepSeek V4.1 container (7,680 WNR3-CZ records in ceil form), and decoded its records in 1/23 of the time of the fast CPU decoder on all threads ([research/vulkan-real-20261116](research/vulkan-real-20261116/README.md)). It is not in any engine.
- **Know what a proposed format change would touch:** [docs/WEX41-STATUS.md](docs/WEX41-STATUS.md) goes through the external "WEX 4.1" proposal of 2026-11-30 point by point (done, partly done, not done, measured and rejected, or a wrong premise), lists the open items and the ids already taken; WEX4 stays 4.0.
- **Check a result:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for the measurement tables, `docs/reports/` for the dated reports behind them, [research/README.md](research/README.md) for the runs with their scripts and raw output.

## Layout

```text
README.md  STATUS.md  CHANGELOG.md  CONTRIBUTING.md   front page, what runs today, format changes, rules
SECURITY.md  CITATION.cff  CODE_OF_CONDUCT.md   how to report a vulnerability, how to cite, conduct
LICENSE  NOTICE  THIRD_PARTY_NOTICES.md              Apache-2.0 text, attribution notices, third-party material
check_repo.py  sync-map.tsv    self-check (links, c/ file map and its third_party/wnr4 copies, licence headers, privacy; with --commits, the addresses and the privacy of commits) and the map of c/ files to the maintainer's tree
assets/        the logo (light and dark), the mark, and the source image of the social preview (set in the repository settings);
               charts/ the README charts (light and dark PNG), drawn by scripts/make_charts.py
.github/       CI workflows (`changes` path-filtering, always-on `repo-check`, Linux x86-64/ARM64 incl. `linux-clang`/`linux-arm-sve`, macOS GNU gcc + Apple clang, Windows; ASan/UBSan incl. `linux-arm-sanitizers-replay` & `macos-clang-sanitizers`, TSan & MSan; 4-OS `libwex` matrix with its CMake build; compile-only `cuda-build`; Go & Rust readers on all 159 vectors; libFuzzer harnesses, `libwex` included; opt-in Vulkan/ARM-speed/I/O/colibri-headers jobs), issue forms, pull-request checklist
c/             engine-side WEX code in the colibri c/ layout; pull requests may change it
  *.h *.c *.cuh   format, codecs, CPU and CUDA decoders (WNR3, and WNR4 in wex_decode.c), the standalone store, wex4.h,
                  wex4_tensors.h, the engine stores qwen38_wex.h, glm53_wex.h, inkling2/inkling_wex.h, qwen36_gguf_wex4.h
  tools/          container writers, the WNR3 builder and its encoder DLL, the CUDA helper (features 1 to 1024), benches
  tests/          format, store, repack, WNR3, WNR4 and Qwen3.8 tests; several build only inside a full engine tree
  third_party/wnr4/  copies of six wnr4/ headers that files of c/ include by that path (wnr4/ is canonical)
wex4/          WEX4, repo-only: Python reference (`wex4.py`), converter (`wex4_convert.py`: `pack --experts raw|nr3|fp8|int4`, `--extra`, `--threads N`, `train`, `unpack [--sha-only]`, `check`, `upgrade`, `downgrade`), community layout packer (`wex4_cluster_layout.py`), pre-bit restamper (`wex4_restamp.py`), GGUF/WNR4 packers (`gguf2wex4.py`, `wnr4mx.py`, `wnr4gg.py`, `wnr4i4.py`), C tools, tests, reviews, research
  vectors/        conformance vectors: valid and invalid files with the verdict a reader must give
wnr4/          the WNR4 codec (codec 8): wnr4.h (MX/NV), wnr4_gg.h (GG) and wnr4_i4.h (I4) on CPU; wnr4_cuda.cuh, wnr4_gg_cuda.cuh and wnr4_i4_cuda.cuh on CUDA
  tools/          tool APIs for Python (wnr4_tools.c, wnr4_gg_tools.c, wnr4_i4_tools.c) and the CUDA helper (wnr4_cuda_bridge.cu, ABI 6)
  tests/          CPU tests (test_wnr4.c, test_wnr4_gg.c, test_wnr4_i4.c), GPU tests (not in CI) and the GG expert sampler
impl/          readers written from the specifications alone, not from the code here
  go-wex4/        WEX4 reader, verifier and writer in Go, with WBP1, WNR3, and WNR4 (MX/NV/GG/I4) decoders and a WNM2 trainer; SPEC-NOTES.md: what the specs left open
  rust-wex4/      WEX4 reader and verifier in Rust, with WBP1, WNR3, and WNR4 (MX/NV/GG/I4) decoders and its own SHA-256; SPEC-NOTES.md, and differential.py against the C and Python readers
libwex/        C99 library over WEX4 containers (ABI v1, added 2026-11-27; like the rest of the code here, no release and no stability promise yet): the store with its compressed-RAM cache,
               verification, an optional CUDA backend, Python bindings, a CLI with an HTTP and an MCP server, five adapters; its own Makefile, CMake files and tests (libwex/README.md)
scripts/       repo-only checks: check_all.sh (the CPU checks that need only gcc and Python), build_cpu_check.sh, build_wnr4_check.sh, sanitize_c.sh and sanitize_libs.c, verify_wex1.py and its test; make_charts.py, chartstyle.py and expert_bytes.py (the README charts)
bench/         hardware benchmark for testers (bench.py, Linux and Windows) and the Linux and macOS read paths for expert records (wex_io.py)
archive/       the WNR2 lab code (encoder, trainer, checks) and its benches, kept for the record
models/        trained WNM2 models: DeepSeek V4 Flash 0731 and V4.1 REAP-192
fixtures/      the tiny V4.1 model and the makers of synthetic experts
integration/   engine, backend and host excerpts, build scripts, patches
docs/          living pages: index, architecture, glossary, benchmarks, integration guide, help wanted, WNR2 reference, WNR3, WEX4 and WNR4 specs, the Vulkan design note
  reports/        dated, frozen reports (some in Italian)
  i18n/           short summaries of this README in Spanish, French, German and Simplified Chinese
research/      dated lab runs, frozen; README.md is the index
docs/NEXT-FORMAT-SPEC.md         stub: a comment in c/wex4.h still names this path
```

## Where the code lives

The 54 files under `c/` are this repository's engine-side code, and pull requests may change them. The same files are also carried in the maintainer's application tree (under `src/colibri/c/`, same relative paths) and are being integrated into colibri's `dev` branch; the maintainer keeps the copies in step, and `sync-map.tsv` maps each file to its path there. They are not all byte copies: on 2026-12-04, 46 of the 54 were the bytes of the other tree's committed file once the licence header is removed, and 8 differ on purpose (rows marked `kept` in `sync-map.tsv`, four of them until an owner decision on their wording; [STATUS.md](STATUS.md#other-copies-of-c)). `archive/` came from the maintainer's lab folder, `integration/` quotes engine code that is not in this repository, `research/`, `models/` and `fixtures/v41-tiny` are copies of lab results, the rest was written here. To check the links, the file map, the licence headers and the privacy patterns:

```sh
python -I check_repo.py
```

It exits with 1 when a relative Markdown link or its anchor is broken, when a file under `c/` has no row in `sync-map.tsv`, when a copy under `c/third_party/wnr4/` differs from its `wnr4/` file, when a source file outside `research/` has no SPDX licence header, or when a tracked file holds a user-profile path, a personal e-mail address or an access token. The maintainer's comparison with the other tree (`--source <TREE>`) and what may be written here: [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

Copyright 2026 Ludovico Zanichelli. Everything in this repository (code, specifications, documentation, models, fixtures and research data) is licensed under the [Apache License 2.0](LICENSE), except the third-party material listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), which keeps its own licence. Source files start with an SPDX header (`SPDX-License-Identifier: Apache-2.0`); the frozen run folders under `research/` mostly have none and are covered by this paragraph.

- [NOTICE](NOTICE) holds the attribution notices that section 4(d) of the licence asks you to keep when you redistribute this work, including the one of [colibri](https://github.com/JustVugg/colibri) (Apache-2.0, Copyright 2026 Vincenzo Fornaro). The files derived from colibri are listed there, and each one names its colibri source in its header and says that it was modified.
- If you redistribute this repository or a work based on it, include `LICENSE` and `NOTICE`, keep the notices in the files, and mark the files you changed.

**How to cite.** [CITATION.cff](CITATION.cff) has the metadata (GitHub shows it as "Cite this repository"). Name the author, the title, the year and the commit you used:

```text
Ludovico Zanichelli. WEX: expert-container formats for streamed Mixture-of-Experts inference
(WEX1-WEX4 containers, WNR2/WNR3/WNR4 record codecs). 2026. https://github.com/KairaCode/Wex-WRN2, commit <sha>.
```

## Security

A WEX file is untrusted input for the WEX4 readers. How to report a vulnerability, which code is supported and what the formats do not protect against: [SECURITY.md](SECURITY.md).

## Model weights

This repository ships no model weights, and it does not accept them: real containers (`*.wex`, git-ignored) and checkpoints stay outside it. A WEX container built from a checkpoint holds that checkpoint's weights and is under the checkpoint's licence, not this one. What is here instead:

- `models/*.wnm2` and the lab models under `research/`: symbol-frequency tables computed from the routed experts of DeepSeek V4 Flash 0731 and DeepSeek V4.1 Flash 1017 REAP-192 (both MIT, Copyright (c) 2023 DeepSeek). They are statistics, not weights.
- `fixtures/v41-tiny/`: a synthetic test model with seeded random weights at toy shapes, written by colibri's `tools/make_dsv41_tiny.py`.
- `research/`: measurements (counts, sizes, entropies, hashes) of records of those checkpoints and of other public checkpoints named in THIRD_PARTY_NOTICES.md, and, under `research/wnr3-20261107/team3/other-tensors/data/`, copies of DeepSeek inference code, a model card and safetensors headers (MIT; licence text next to them).

The source and licence of each of these is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). A fixture or data file derived from real weights is added only together with a row there that names its source and licence.

## Contributing

Contributions are welcome under the Apache License 2.0, inbound = outbound; a contributor's commits carry a `Signed-off-by` line (Developer Certificate of Origin). The rules, including the privacy rules and how `c/` is kept in step with the other trees that carry it, are in [CONTRIBUTING.md](CONTRIBUTING.md). Tasks to pick up: [docs/HELP-WANTED.md](docs/HELP-WANTED.md).

## In breve (italiano)

Sintesi del 2026-12-04 di questa pagina; dove i due testi differiscono, vale quello inglese.

- **Cos'è.** WEX è un formato di file, senza perdita, per gli expert dei modelli Mixture-of-Experts (`125B–321B+`): un file di record allineati a 4096 byte, uno per expert, che il motore legge da NVMe con una sola lettura mentre genera. WEX4 aggiunge un header e un indice con lo SHA-256 di ogni record; WNR3 (codec 5) e WNR4 (codec 8: MX, NV, GG, I4) sono le codifiche rANS senza perdita dei record (`required_features` bit 2 `0x4` `WNR4_EXPERT` per i record EXPERT codec 8, con lo switch `WEX4_LEGACY_WNR4_EXPERT` per i file scritti prima; i due file WNR4-MX di quel periodo sono stati ri-timbrati il 2026-11-28). L'SDK C99 [`libwex/`](libwex/README.md) incapsula lettore, cache L2 in RAM compressa, I/O asincrono e backend CUDA opzionale dietro una sola API.
- **Senza perdita, non è una quantizzazione.** Come con uno ZIP, si riottengono gli stessi pesi che sono stati salvati: gli stessi byte, oppure, con lo zero canonico, gli stessi numeri (uno zero scritto "-0" torna scritto "+0"). WEX non arrotonda, non quantizza e non pota niente. La precisione dei pesi si perde prima di WEX: nella quantizzazione fatta dall'editore del modello o da terzi (AMD per Qwen3.8 MXFP4; per gli export int4-g64 e per i GGUF pubblicati la scheda del modello non dice chi), e nella potatura REAP di DeepSeek V4.1 fatta da terzi. Come verificarlo (anche direttamente contro i safetensors originali con `wex4/wex4_convert.py check`): [Check it yourself](#check-it-yourself).
- **Cosa gira oggi** (sintesi del 2026-12-04; fa fede [STATUS.md](STATUS.md)).
  - **DeepSeek V4.1 REAP-192:** entrambi i profili (`v41gpu`, `v41gpu-wnr4`) leggono WEX4 + WNR4-MX (**122,87 GB**, **0,851** del decodificato, root `f98cddf3...` fissata) su due NVMe (`U:` + `C:`, 38/62); il file WNR3-CZ (`123,3 GB`, `0,854`) resta pubblicato.
  - **Qwen3.8-Flash-Next 125B-A6B:** dal 2026-12-03 WEX4 + WNR4-MX `G=32` `pb=5` (**56,33 GB**, **0,8777** del decodificato, byte-exact, root `bf8616b3...`, non pubblicato) su `U:` + `C:`. Cambi del motore misurati su questo container, riportati dal manutentore senza log tracciato: warmstart di `8.832` expert in `1,91–2,32 s`; `163,27 tok/s` con campionamento (`temp=0.6, top_p=0.95`, sampler su GPU e MTP su CUDA), `+70,4%` rispetto alla corsa `MTP=0` con sampler su CPU (`95,84`), senza un controllo dell'output registrato per le corse campionate; `151,99 tok/s` greedy, riportato bit-exact.
  - **GLM-5.3-Flash-Uncensored 321B-A15B:** dal 2026-12-03 WEX4 + WNR4-I4 (**146,60 GB**, **0,8363** del decodificato, **-34,8 GB** rispetto ai safetensors, `wex4_verify` EXIT 0); su un solo NVMe PCIe 3.0, warmstart `17,8 → 15,2 s` (`-14,6%`) e decode a freddo `69,7 → 33,7 s` (**2,07×**), riportati senza log tracciato.
  - **GPU e `libwex`:** decoder CUDA v2 a **366,5 GB/s** su record WNR4-MX `G=32` reali (`0,085 ms` per un record), bit-exact su `sm_61`, `sm_86` e `sm_120`; `libwex` raggiunge **57,15–64,04 GB/s** dalla cache L2 pinned e taglia del **20,9%** la latenza cold NVMe + SHA-256. La proposta esterna "WEX 4.1" e il suo stato: [docs/WEX41-STATUS.md](docs/WEX41-STATUS.md).
- **Come provarlo.** `bash scripts/check_all.sh` compila e lancia i controlli su CPU (test dei formati, il percorso di lettura WNR4 di `c/`, lettori e convertitori WEX4, 159 vettori di conformità, decoder WNR3 veloce) e il controllo del repository, e `bash libwex/scripts/test_libwex.sh` esegue la suite di `libwex`, tutto senza GPU e senza modelli; se tutto va bene l'ultima riga di `check_all.sh` è `all checks passed`, con codice di uscita 0. I prerequisiti sono nella sezione [Try it in ten minutes](#try-it-in-ten-minutes). La CI esegue fino a 25 job su 4 piattaforme (Linux x86-64/ARM64, macOS Apple silicon GNU gcc / Apple clang, Windows), inclusa la matrice 4-OS per `libwex`, la compilazione CUDA, sanitizer, fuzzing e i lettori indipendenti in Go e in Rust (tutti e 4 i kind WNR4).
- **Da dove cominciare.** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) per l'insieme, [docs/WEX4-SPEC.md](docs/WEX4-SPEC.md), [docs/WNR3-SPEC.md](docs/WNR3-SPEC.md) e [docs/WNR4-SPEC.md](docs/WNR4-SPEC.md) per i byte, [libwex/README.md](libwex/README.md) per l'SDK C99, [impl/go-wex4/](impl/go-wex4/README.md) per l'implementazione in Go scritta dalle sole specifiche, [docs/COLIBRI-INTEGRATION.md](docs/COLIBRI-INTEGRATION.md) per collegare un motore, [docs/HELP-WANTED.md](docs/HELP-WANTED.md) per i compiti aperti, [CONTRIBUTING.md](CONTRIBUTING.md) per contribuire, [SECURITY.md](SECURITY.md) per segnalare una vulnerabilità.
- **Licenza.** Apache 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)). Il repository non contiene pesi di modelli. Alcuni report datati in `docs/reports/` sono in italiano.
