# Published WEX4 containers and the application's download catalogue (2026-12-04)

> **Dated report**, written on 2026-12-04. It records the public file list of [KairaCode/Kaira-WEX4-Experts](https://huggingface.co/KairaCode/Kaira-WEX4-Experts) as read that day and compares it with [STATUS.md](../../STATUS.md) and with the application's download catalogue. It is not edited afterwards. No container was downloaded or opened for it: sizes, dates and hashes are those that Hugging Face lists, roots and record counts are those that the model card states, and nothing here was verified against the bytes of a file.

## Sources

| Id | Source |
|---|---|
| H1 | The Hugging Face API, `GET https://huggingface.co/api/models/KairaCode/Kaira-WEX4-Experts/tree/main?recursive=true&expand=true`, read on 2026-12-04 at 22:34 UTC: path, size in bytes, date of the last commit and LFS SHA-256 of every file. The model record (`/api/models/KairaCode/Kaira-WEX4-Experts`) gave commit `6a622298b2e2ec487e95e734484276f6bb0c090d`, last modified 2026-11-28 16:57:51 UTC, public, not gated |
| H2 | The model card of that commit (`README.md`, 36,030 B): the tables "What changed the weights before they reached our file", "Files", "Integrity" and "Size" |
| C1 | The application's download catalogue, `src/host/models-catalog.json` of the maintainer's application tree (`<TREE>`, commit `122ae377`, not public) |
| R1 | [STATUS.md](../../STATUS.md) (last verified 2026-12-03), [docs/WEX4-SPEC.md](../WEX4-SPEC.md) section 14.1, [wex4/gguf2wex4.py](../../wex4/gguf2wex4.py) |

## The published files (H1)

26 files: 14 containers in 10 model folders (the same counts as the listing of 2026-11-27 that [STATUS.md](../../STATUS.md) quotes), 1 file of prediction gates, 3 small JSON or text files of the DeepSeek folder, 2 provenance notes, 4 licence files, the model card and `.gitattributes`. The SHA-256 column gives the first 16 hex digits of the LFS SHA-256 that Hugging Face lists for the whole file; it is not a WEX4 root.

| Path | Bytes | Last commit | SHA-256 of the file (first 16 hex digits) |
|---|---:|---|---|
| `.gitattributes` | 3,022 | 2026-11-27 | not LFS |
| `README.md` | 36,030 | 2026-11-28 | not LFS |
| `cyber-tiel-coder-35b-a3b/cyber_tiel_coder_35b_a3b_mtp.wex4` | 20,033,175,552 | 2026-11-27 | `4cbfe5e2f78fe9df` |
| `deepseek-v4-flash-0731/v4_flash_0731_experts.wnr4.wex` | 123,115,499,520 | 2026-11-27 | `f4178513030ec33e` |
| `inkling-2-mini/inkling2_mini_int4g64.wnr4i4.wex` | 12,109,963,264 | 2026-11-27 | `6bde80144512f066` |
| `inkling-2-mini/inkling2_mini_nvfp4.wnr4nv.wex` | 14,048,350,208 | 2026-11-27 | `99f96dda3e7e0d72` |
| `lfm2.5-24b-a2b/lfm25_24b_a2b_q4kxl.wex4` | 14,878,310,400 | 2026-11-27 | `a4c560dd3828ad90` |
| `licenses/DeepSeek-V4-Flash-0731-LICENSE.txt` | 1,084 | 2026-11-27 | not LFS |
| `licenses/DeepSeek-V4.1-Flash-1017-LICENSE.txt` | 1,084 | 2026-11-21 | not LFS |
| `licenses/NOTICE.md` | 2,297 | 2026-11-27 | not LFS |
| `licenses/Qwen3.8-Flash-Next-LICENSE.txt` | 3,235 | 2026-11-21 | not LFS |
| `mellum-2.1-12b-a2.5b/mellum21_12b_a25b_q6k.wex4` | 10,885,849,088 | 2026-11-27 | `b7a8e914dac27280` |
| `nemotron-3.5-super-vl/nemotron35_super_vl_nvfp4.wnr4nv.wex` | 57,976,958,976 | 2026-11-25 | `1d9a8d5733b35f5a` |
| `provenance/q38_experts.wex.verified.pre-wex4` | 123 | 2026-11-15 | not LFS |
| `provenance/v4_flash_experts.nr3.wex.verified.pre-wex4` | 177 | 2026-11-15 | not LFS |
| `qwen38-gsq-iq1m/qwen38_flash_next_gsq_iq1m.wnr4gg.wex` | 57,821,315,072 | 2026-11-25 | `df943c94067445cb` |
| `qwen38-int4g64/qwen38_flash_next_int4g64.wnr4i4.wex` | 53,961,261,056 | 2026-11-28 | `1979814f9ce47012` |
| `qwen38-mxfp4/q38_experts.nr3.wex` | 56,558,764,032 | 2026-11-21 | `abddc4243b56a109` |
| `qwen38-mxfp4/q38_experts.wex` | 64,251,047,936 | 2026-11-15 | `9f6caa9a1e4e5ffe` |
| `qwen38-mxfp4/q38_experts.wnr4.wex` | 56,847,855,616 | 2026-11-28 | `8135a6a84b10ee19` |
| `v41-reap/coli_usage_seed.txt` | 37,457 | 2026-11-27 | not LFS |
| `v41-reap/dsv41_engram.json` | 876,024 | 2026-11-27 | not LFS |
| `v41-reap/engram_pointer.json` | 1,108 | 2026-11-27 | not LFS |
| `v41-reap/v41_pred_gates.bin` | 151,447,640 | 2026-11-27 | `c2a280a093b58d68` |
| `v41-reap/v4_flash_experts.nr3.wex` | 123,312,910,336 | 2026-11-15 | `203d55dc96f5c2fe` |
| `v41-reap/v4_flash_experts.wnr4.wex` | 122,872,295,424 | 2026-11-28 | `67bdd39119e728da` |

Every size of a container in this list equals the size the model card gives for it (H2), and every hash equals the start of the whole-file SHA-256 of its "Integrity" table.

**Against [STATUS.md](../../STATUS.md).**
- `qwen38-mxfp4/q38_experts.wnr4.wex` is the `G=8` file re-stamped on 2026-11-28 (H2 lists its root `ce8bca0d...` and "re-stamped 2026-11-28, records unchanged"; [wnr4-restamp-20261128.md](wnr4-restamp-20261128.md)). The `G=32` file that went into production on 2026-12-03 (56,326,574,080 B, root `bf8616b3...`) **is not published**.
- `v41-reap/v4_flash_experts.wnr4.wex` is the re-stamped V4.1 file (root `f98cddf3...`, `required_features` `0x5` in H2). Of the two pre-bit files that STATUS lists with `required_features` `0x0`, none is published any more in that form.
- `qwen38-int4g64/qwen38_flash_next_int4g64.wnr4i4.wex` is the `G=4` production build (53,961,261,056 B, root `4893128789aebf5b258a702503c77afeab7a1f304971a942238cf5477e775d7c` in H2 and in STATUS); it replaced the `G=32` file on 2026-11-28.
- `qwen38-gsq-iq1m/qwen38_flash_next_gsq_iq1m.wnr4gg.wex` is a WNR4-GG container that STATUS does not list: a whole two-shard GGUF (`Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`), 13,809 records, 37,944 tensors, 0.990 of 58,397,560,320 B, root `fbc259fdc37a672b039276d167cd84376422514fa4d192776852b94b6911ef12` (H2). The WNR4-GG container in STATUS is another one (UD-IQ1_M experts, 33,377,181,696 B), and it is not published.
- The GLM-5.3-Flash-Uncensored WNR4-I4 container of STATUS (146,603,069,440 B) is not published, and C1 has no entry for it.
- The `nemotron-3.5-super-vl` file is the one whose records STATUS describes as not EXPERT-flagged; its last commit (2026-11-25) predates the listing STATUS quotes, so that open point is unchanged.

## Catalogue entries outside the STATUS tables (C1)

C1 has 15 entries; 11 of them are in its category `kaira-wex4` and download a file of H1. Five of those describe files that the tables of [STATUS.md](../../STATUS.md) do not list as published files. The `disk_gb` values are **catalogue estimates written by hand, not measurements**; the measured size is the H1 column.

| C1 entry (`id`) | C1 `wex_format` | C1 `disk_gb` | Published file (H1), bytes | What the file holds (H2) | Where the lossy step happened (H2) |
|---|---|---:|---:|---|---|
| `kaira-wex-cyber-tiel-coder-35b` | WEX4 RAW | 20.0 | `cyber_tiel_coder_35b_a3b_mtp.wex4`, 20,033,175,552 | routed experts of the `UD-Q4_K_XL` GGUF plus its GGUF header blob, 10,496 RAW records (41 x 256), root `0aaecf2470b99e8e26f4fdaa954df0ee05711e2a6f7c89bddf67c8c73cefd950`, `wex4_verify` passed | the `UD-Q4_K_XL` GGUF quantization published as `peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP` (H2); who quantized it: not stated |
| `kaira-wex-lfm25-24b-q4kxl` | WEX4 RAW | 14.9 | `lfm25_24b_a2b_q4kxl.wex4`, 14,878,310,400 | the whole GGUF packed with `gguf2wex4.py`, 2,750 records, 7,610 tensors, root `cbcd7d58072b7146f9205b146367f467737d84b1fe8e9491296ac98306d8efcd`; `gguf2wex4.py unpack --check` rebuilt the GGUF with its SHA-256 | a `UD-Q4_K_XL` GGUF quantization of `LiquidAI/LFM2.5-24B-A2B-Base`; who made the GGUF: not stated (C1 leaves `base_repo` empty) |
| `kaira-wex-mellum21-12b-q6k` | WEX4 RAW | 10.9 | `mellum21_12b_a25b_q6k.wex4`, 10,885,849,088 | the whole GGUF packed with `gguf2wex4.py`, 2,051 records, 5,631 tensors, root `575cb024b7ee9f8719c8d114e34cd697fbfb87d9b9cb9d676d269290c4ae1e98`; rebuilt with its SHA-256 as above | a `Q6_K` GGUF quantization of `JetBrains/Mellum2.1-12B-A2.5B-Thinking`; who made the GGUF: not stated (C1 leaves `base_repo` empty) |
| `kaira-wex-inkling2-mini-wnr4i4` | WNR4-I4 | 12.1 | `inkling2_mini_int4g64.wnr4i4.wex`, 12,109,963,264 | WNR4-I4 (codec 8, kind 3), planar, `G=32`, 3,072 records (24 x 128), 0.880 of 13,765,705,728 B raw, root `01ee37273615f1e826fcbac8e894fdf823cdd0fca614af85636327d7be9253e2` | an "INT4-g64 export" of the routed experts of `thinkingmachines/Inkling-2-Mini`; who made the export and how: not stated |
| `kaira-wex-qwen38-int4g64-wnr4i4` | WNR4-I4 | 53.3 | `qwen38_flash_next_int4g64.wnr4i4.wex`, 53,961,261,056 | WNR4-I4, `G=4`, 24,576 records, 0.794 of 67,995,492,352 B RAW, root `48931287...` (above) | an "INT4-g64 export" of the Qwen3.8-Flash-Next routed experts (symmetric int4, one F32 scale per 64 weights); who made it and from which checkpoint: not stated |

Notes on the table:
- **GGUF containers and blob kind 32.** By [WEX4-SPEC](../WEX4-SPEC.md) section 14.1, `gguf2wex4.py pack` keeps the bytes of each GGUF part before its tensor data as one blob of kind 32 and sets `optional_features` bit 1 (GGUF_SOURCES). H2 says that the LFM2.5 and Mellum files were packed with `gguf2wex4.py` as whole GGUFs, and that the Cyber-Tiel file holds the routed experts and a GGUF header blob, which is the `--experts-only` form of the same section (the trunk stays in the GGUF; unpack refuses such a file). The engine that reads the Cyber-Tiel file says in its source that the container "is written by Wex-WRN2 wex4/gguf2wex4.py" and checks each part's header against "the blob (kind 32)" (`qwen36_gguf_wex4.h` of `<TREE>`). The header pages of the published files were **not read** for this report, so the kind-32 blobs and optional bit 1 are what the specification and the card imply, not a reading of the files. The Cyber-Tiel file is not a whole GGUF.
- **`disk_gb` against H1.** One estimate of the 11 differs from its published file by more than rounding to one decimal: the Qwen3.8 INT4-g64 entry gives 53.3 for a file of 53.96 GB (53.3 is close to the `G=32` archive of STATUS, 53,294,047,232 B, which is no longer published). The other ten match H1 to one decimal (GB of 10^9 bytes).
- **Inkling-2-Mini INT4-g64.** This repository's own measurement of kind I4 on an int4-g64 export of Qwen3.8 is negative (0.88139 of raw on 256 held-out records against 0.8406 for zstd -19: [research/wnr4-i4-20261122](../../research/wnr4-i4-20261122/README.md), as [STATUS.md](../../STATUS.md) notes). Nothing in this repository measures the published Inkling file.

## Qwen4-35B-A3B

C1 has two Qwen4-35B-A3B entries, both outside the `kaira-wex4` category: `qwen4-35b-a3b-gguf` (repository `ggml-org/Qwen4-35B-A3B-GGUF`, files `Qwen4-35B-A3B-Q4_K_M.gguf` and `mmproj-Qwen4-35B-A3B-BF16.gguf`, `disk_gb` 36.5) and `qwen4-35b-a3b-fp8` (repository `Qwen/Qwen4-35B-A3B-FP8`, `disk_gb` 58.0, described as "convertible to WEX4"). **There is no WEX container of Qwen4-35B-A3B**: none in H1, none in C1, none in STATUS.

## Lossy step of the other published files (H2)

The card's own column, summarised. Every WEX4 file stores the weights it was given without changing a value (byte-exact, or value-exact with canonical zero for the three DeepSeek files); the loss of precision happened before:

| Published file | Where the lossy step happened |
|---|---|
| `qwen38-mxfp4/q38_experts.wex`, `.nr3.wex`, `.wnr4.wex` | AMD's MXFP4 release `amd/Qwen3.8-Flash-Next-Quark-MXFP4` |
| `v41-reap/v4_flash_experts.nr3.wex`, `.wnr4.wex` | DeepSeek's MXFP4 release of DeepSeek-V4.1-Flash-1017, then the REAP pruning to 192 of 384 experts per layer published as `patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-MXFP4` |
| `deepseek-v4-flash-0731/v4_flash_0731_experts.wnr4.wex` | DeepSeek's MXFP4 release of DeepSeek-V4-Flash-0731 |
| `nemotron-3.5-super-vl/nemotron35_super_vl_nvfp4.wnr4nv.wex` | NVIDIA's NVFP4 release `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` |
| `inkling-2-mini/inkling2_mini_nvfp4.wnr4nv.wex` | the mixed NVFP4 / MXFP8 release `thinkingmachines/Inkling-2-Mini` |
| `qwen38-gsq-iq1m/qwen38_flash_next_gsq_iq1m.wnr4gg.wex` | a 2-bit GGUF quantization named `Qwen3.8-Flash-Next-GSQ-RCO-IQ1_M`; who made it: not stated |
