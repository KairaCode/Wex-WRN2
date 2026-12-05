# c/ mirror sync with the application tree (2026-12-04)

> **Dated report (2026-12-04).** Records one sync of [`c/`](../../c/) with the maintainer's application tree; it is not edited afterwards. What runs in production: [STATUS.md](../../STATUS.md). The rules of the mirror: [CONTRIBUTING.md](../../CONTRIBUTING.md) rule 1 and [sync-map.tsv](../../sync-map.tsv).

`<KAIRA>` below is a checkout of the maintainer's application tree (CONTRIBUTING writes `<TREE>`); its `src/colibri/c/` carries the files of `c/`. Every file was read from the committed tree only (`git -C <KAIRA> show origin/master:src/colibri/c/<path>`), at `origin/master` = `122ae3773c64d8d18975945164bd65688a1d2121` (commit date 2026-12-04). The previous sync is the one line 1 of `sync-map.tsv` named until now: `016746f04fd7`, 2026-11-28.

**In short.**
- `c/` now carries the source tree's WNR4 read path (codec 8, kinds MX, I4 and GG) in `c/wex_decode.c`, `c/wex_decode.h`, `c/qwen38_wex.h` and the helper `c/tools/wex_cuda_bridge.cu` (feature value **2047** = bits 1 to 1024, read from its `wex_cuda_helper_features()`), with the tests that go with them.
- 13 new files: the WEX4 stores `c/glm53_wex.h`, `c/inkling2/inkling_wex.h`, `c/qwen36_gguf_wex4.h`, `c/wex4_tensors.h`; the GPU-free WNR4 test `c/tests/test_wex_wnr4.c` with `c/tests/wnr4_fixture.h`; `c/tests/test_v4_wex_crc_policy.c`; and the six WNR4 headers the files of `c/` include, under `c/third_party/wnr4/` (copies of the canonical `wnr4/` files, checked by `check_repo.py`).
- 54 rows (41 before): 46 files identical to the source tree once the licence header is removed, 8 kept on purpose with their reason in the third column of `sync-map.tsv`, 18 source files left out with their reason.
- `c/third_party/wnr4/wnr4.h` needs the new `wnr4/wnr4.h` of the WNR4 code unit: the branch merges that unit, so it goes in after it or with it (section 4). The fuzz harnesses `wex4/fuzz/fuzz_q38_wex.c` and `wex4/fuzz/fuzz_wnr3_cuda.cpp` (with `cuda_host.py`) are adapted to the new `c/qwen38_wex.h` and `c/tools/wex_cuda_bridge.cu` (section 7). Some repo-only behaviour and tests are lost, with no equivalent in the source tree (section 5), and four choices are the owner's (section 9).

## 1. Before

`python -I check_repo.py --source <KAIRA> --ref origin/master` on `public/main` (`3cf2450`):

```text
mirror   FAIL: 41 rows in sync-map.tsv, 41 files under c/, 24 identical to source origin/master 122ae3773c64 (recorded sync 016746f04fd7 2026-11-28; 23 of them once the licence header the source lacks is removed), 24 errors, 31 warnings
```

The 24 errors: 17 files that differ and 7 rows whose source file changed after `016746f04fd7` (line 1 stale). The 31 warnings: source files that look like format code and have no row.

## 2. Per-file decisions (the 17 files that differed)

Three versions of each file were compared: base = `<KAIRA>` at `016746f04fd7`, ours = the file here at `3cf2450` without its licence header, theirs = `<KAIRA>` at `origin/master`. "Changed" means the bytes differ from base: for theirs, `git -C <KAIRA> diff 016746f04fd7 origin/master -- <path>` is not empty; for ours, `without_licence()` of the file is not base. "Taken" means the bytes of theirs, with the licence header this file has here put back (`without_licence()` of the result equals theirs byte for byte).

This is not a 3-way merge. Where only this repository changed a file, a merge would keep ours; the files of `c/` are a byte mirror (CONTRIBUTING rule 1: they are never edited here, only re-synced), so such a file is taken from the source tree all the same unless its row is kept, and what that drops is listed in section 5.

| File | Changed since base | Decision |
|---|---|---|
| `c/tests/test_v4_gpu_priority.c` | the source tree only (a `V4_HEAT_DECAY` test) | taken |
| `c/tests/test_wex_fast_decode.c`, `c/tools/wex_palette.py`, `c/tools/wexio_probe.py`, `c/wex_neural_rans.h` | this repository only: `4bcbaad` put neutral wording where the source tree names the application; theirs = base | **kept**: owner decision pending (D1, section 9) |
| `c/wex_decode.c`, `c/qwen38_wex.h`, `c/tools/wex_cuda_bridge.cu` | both: the source tree's WNR4 path and later changes; here the review fixes of 2026-11-21, helper feature 256 and PR #84 | taken (D2, section 9) |
| `c/wex_decode.h` | this repository only (the feature-256 macro, review fixes); theirs = base | taken by the byte-mirror rule (D2); a merge would keep ours |
| `c/tests/fake_wex_cuda.c` | both (feature 256 written in both trees) | taken |
| `c/tests/test_wex_nr3_gpu.cu` | this repository only (its own feature-256 checks); theirs = base, which has the source tree's scratch and WNR4 checks | taken by the byte-mirror rule; a merge would keep ours. The checks this drops are in section 5 |
| `c/tests/test_qwen38_mxfp4.c`, `c/tests/test_v4_wex_nr3.c` | this repository only: an older copy without the WNR4 tests of base; theirs = base (the source file uses CRLF line ends, kept) | taken |
| `c/tools/wex4_verify.c` | this repository only; theirs = base | **kept**: strict here on purpose (a pre-bit WNR4 file does not open, exit 2); the source tree opens it in legacy mode on purpose (its test says so in a comment) |
| `c/tests/test_wex4_verify.c` | both | **kept**, with `c/tools/wex4_verify.c` |
| `c/expert_store_wex.c` | both | **kept**: here a missing container is refused with its path in the error (tested by `test_default_path`); the source tree still falls back to the planned store on purpose. Its other changes since base (concurrent load with the mutex dropped during I/O, per-thread FLS events, `WEX_SLOTS_PER_LAYER`) are the same design PR #84 brought here |
| `c/tests/test_expert_store_wex.c` | this repository only (`test_default_path`); theirs = base | **kept**, with `c/expert_store_wex.c` |

What the kept files do not take from the source tree:
- `c/expert_store_wex.c`: its `WEX_SLOTS_PER_LAYER` parse (`atoi`, at least 8, capped at the experts per layer; here `strtol`, 1 to 4096) and its prefetch that takes the lock per key (here the lock is held across the key loop and dropped only around the I/O).
- `c/tests/test_wex4_verify.c`: the source copy also tests `wex4_tensors.h` (`wex4_ts_open` with no output, a valid root and a 65-character pin). `c/wex4_tensors.h` is now mirrored, and that test is its only one: it is not run here until `wex4_verify` is aligned or the test is split out.

## 3. Rows added and files left out

Rows added (each file read in full before; no private path, host name or address in any of them, but four of them name the maintainer's application, which section 9 lists under D1):

| File | What it is |
|---|---|
| `c/glm53_wex.h` | WEX4 WNR4-I4 / RAW expert store of the GLM-5.3 engine (mirrors, batched GPU decode with CPU fallback) |
| `c/inkling2/inkling_wex.h` | WEX4 / WNR4-I4 expert reader of Inkling-2 (4- and 6-tensor records, first-read SHA-256 on with a pinned root or mirrors) |
| `c/qwen36_gguf_wex4.h` | a GGUF's routed experts from a WEX4 container written by `wex4/gguf2wex4.py` |
| `c/wex4_tensors.h` | a tensor-by-name reader, not an expert store: one tensor's bytes out of a WEX4 container of RAW, WBP1 or WNR3 records. At `origin/master` the source tree's `st.h` includes it and calls `wex4_ts_open` and `wex4_ts_load_model`, and `c/glm53_wex.h` calls `wex4_ts_open`; its own header comment still says no engine calls it (section 8) |
| `c/tests/test_wex_wnr4.c`, `c/tests/wnr4_fixture.h` | the WNR4-MX read path of `c/wex_decode.c` on the CPU, no model, no GPU: strict and pre-bit header forms, canonical zero, damaged and foreign records |
| `c/tests/test_v4_wex_crc_policy.c` | the slot choice of `c/v4_wex_crc_policy.h` (lru and clock) |
| `c/third_party/wnr4/{wnr4.h, wnr4_i4.h, wnr4_gg.h, wnr4_cuda.cuh, wnr4_i4_cuda.cuh, wnr4_gg_cuda.cuh}` | the six headers the files of `c/` include by that path (D3, section 9); `wnr4/` stays canonical |

The new files had no licence header in the source tree; each got the two-line header of rule 7 on top (`c/inkling2/inkling_wex.h` had an SPDX line without a copyright line and keeps it below the new header). The six `third_party` headers carry the header already and are byte copies.

Left out, with the reason in a `# left out:` line of `sync-map.tsv` (the check prints it):

| Source file | Reason |
|---|---|
| `tools/kaira_wex_convert.py` | owner decision pending (D4, section 9): the application's own converter, whose progress events are the application's job protocol |
| `tools/wnr4_mx_pack.py` | duplicates `wex4/wnr4mx.py` and loads codec DLLs built in the source tree |
| `tests/test_qwen36_gguf_wex4.py`, `tests/test_qwen38_fp8_wex.py`, `tests/test_qwen38_int4_wex4.py`, `inkling2/tests/test_ink2_wex.py` | engine-only tests: they run an engine binary |
| `tests/test_wnr4_mx_pack.py` | engine-only test of `tools/wnr4_mx_pack.py` and the source tree's converter |
| the other 11 files of `third_party/wnr4/` | canonical here in `wnr4/`, `wex4/` and `research/` |

## 4. After

Line 1 of `sync-map.tsv` is now `# source_commit 122ae3773c64d8d18975945164bd65688a1d2121 2026-12-04`, the output of `git -C <KAIRA> show -s --format='# source_commit %H %cs' origin/master`.

`python -I check_repo.py --source <KAIRA> --ref origin/master`, on this branch after the merge of the WNR4 code unit (`refresh/wnr4-libwex-code-20261204`, whose `wnr4/wnr4.h` has the bytes of `c/third_party/wnr4/wnr4.h`):

```text
mirror   ok: 54 rows in sync-map.tsv, 54 files under c/, 46 identical to source origin/master 122ae3773c64 (recorded sync 122ae3773c64 2026-12-04; 39 of them once the licence header the source lacks is removed), 8 kept, 0 errors, 26 warnings
```

The 26 warnings are the 8 kept rows and the 18 left-out files, each printed with its reason. Before that merge the same command printed `mirror FAIL` with one error, `c/third_party/wnr4/wnr4.h differs from wnr4/wnr4.h`: the source tree's `wnr4.h` has a specialised MX decode loop (136 added lines) that `wnr4/wnr4.h` on `3cf2450` does not have. The branch therefore carries the WNR4 code unit and goes in after it or with it.

## 5. Dropped repo-only hunks

Every hunk that was here and not in the source tree, in the files taken, and whether the source tree has an equivalent:

| File | Hunk dropped | Equivalent in the source tree |
|---|---|---|
| `c/wex_decode.c` | PR #84 lock-free model lookup (count and helper flags published with release stores, read with acquire loads) | yes, with `__atomic` builtins, also for the three WNR4 registries |
| `c/wex_decode.c` | the MSVC branch of those atomics (`InterlockedCompareExchange` / `InterlockedExchange`) | **no**: the source tree uses GCC/Clang builtins only. No build here compiles `c/wex_decode.c` with MSVC, so nothing breaks today |
| `c/wex_decode.c` | `NULL` `dst` guard of the two batch-to-host calls; feature 256 | yes |
| `c/wex_decode.h` | the macro `COLI_WEX_CUDA_BATCH_HOST_SCRATCH` (256u) | the literal `256u`; nothing outside `c/` used the macro |
| `c/qwen38_wex.h` | PR #84 per-thread FLS event pair for the striped read | yes, its own FLS pair with a per-call fallback |
| `c/tools/wex_cuda_bridge.cu` | PR #84 lock-free WNR2 table lookup and registration | yes (`wex_cuda_nr2_find_lockfree`, atomics for every registry) |
| `c/tools/wex_cuda_bridge.cu` | `NULL` `dst` guard of `wex_cuda_decode_batch_to_host_scratch` | yes |
| `c/tools/wex_cuda_bridge.cu` | `#ifndef WEX_CUDA_EXPORT` around the export macro | **no**; nothing here defines the macro before including the bridge, so nothing breaks today |
| `c/tools/wex_cuda_bridge.cu` | the comment of `4bcbaad` that bits 64 (WNR4) and 128 (WNR4-I4) are reserved for the WNR4 extensions of the maintainer's engine tree | not needed: the source copy implements those bits |
| `c/tests/fake_wex_cuda.c` | the header comment's line on feature 256 (batch decode to host scratch, bits 64 and 128 reserved) | **no**: the source copy's header comment lists features 1, 4, 16, 8 and 32 only, while its `wex_cuda_helper_features()` still returns 256 (section 8) |
| `c/tests/fake_wex_cuda.c` | export attribute on Linux/macOS | the build scripts define `__declspec(x)` away there, which gives the same default visibility |
| `c/tests/fake_wex_cuda.c` | argument checks of the scratch call | yes |
| `c/tests/fake_wex_cuda.c` | the scratch call reports a record whose model is not registered (or whose slab cannot be allocated) as 1, unavailable, after writing over its `dst`; the real helper reports an unregistered model as unavailable too | **no**: the source tree reports -1 (refused) |
| `c/tests/test_wex_nr3_gpu.cu` | the feature-256 checks of a single record and of a mixed batch of 10 with 3 bad records | yes: the source copy checks scratch against batch-to-host for each record (`compare_all_paths`) and on WNR3 and WNR4 waves, including mixed corrupt batches |
| `c/tests/test_wex_nr3_gpu.cu` | the `NULL` `dst` check of `wex_cuda_decode_batch_to_host_scratch` (both statuses -1) | **no**: the source copy has no `NULL` `dst` call of any batch entry point |
| `c/tests/test_wex_nr3_gpu.cu` | the scratch call in the thread churn (fresh threads, each through `batch_host_scratch`) | **no**: the source churn runs 4 entry points (direct to host, to device, batch to host, batch to device), not the scratch one |
| `c/tests/test_wex_nr3_gpu.cu` | the scratch pass of the mutation sweep (every mutation of the `.bin` records through `batch_host_scratch`, status equal to the CPU's) | **no**: the source sweep runs batch to device and batch to host only |

Regressions without an equivalent, for the owner to port into the source tree before publishing: the scratch status of `c/tests/fake_wex_cuda.c` (1, not -1, for a record without its model); the three scratch checks of `c/tests/test_wex_nr3_gpu.cu` above (`NULL` `dst`, thread churn, mutation sweep), which no test runs any more; and, optional because no build needs them today, the MSVC atomics of `c/wex_decode.c` and the `#ifndef WEX_CUDA_EXPORT` guard of the bridge.

## 6. Changes to check_repo.py

Each with a `--self-test` case:
1. **Kept column.** A row of `sync-map.tsv` may have a third column `kept: <reason>`. With `--source`, a kept row that differs is a warning that prints the reason; a kept row that no longer differs warns to drop the column. The row format check accepts the column and refuses any other third column.
2. **Left-out lines.** A comment line `# left out: src/colibri/c/<path or folder/>: <reason>` gives the reason a source file has no row; the `not mirrored` warning prints it (a folder entry covers every file below it).
3. **third_party/wnr4.** Every `c/third_party/wnr4/<f>` must be the bytes of `wnr4/<f>` once the licence header is removed (`without_licence()`), always, not only with `--source`. Any difference is an error.
4. **WEX_PRIVATE_NAMES.** An optional comma list in the environment (never committed) adds names to the `user name` and `machine name` patterns, for the other machines and logins of whoever runs the check.
5. **Commit messages.** `--commits` also runs the privacy patterns over every commit message, with `Co-Authored-By:` and `Signed-off-by:` lines that carry a noreply address left out: a profile path or a token fails the commit, the other patterns warn. Only the pattern name is printed, never the text found.

## 7. Checks run

On the desktop (no build):
- `python -I check_repo.py --self-test`: `self-test ok`.
- `python -I check_repo.py`: links, licence and privacy ok; mirror as in section 4 (one error before the merge of the WNR4 code unit, none after it). With `WEX_PRIVATE_NAMES` set to the names of the lab machines, two matches came up in files outside this change, both the Italian word for "laptop" in prose, not a host name.
- `python -I check_repo.py --commits 3cf2450..HEAD`: ok, no address and no privacy warning in the messages.

On a second Windows PC (AMD Ryzen 7 9700X, GTX 1080 Ti 11 GB), MSYS2 UCRT64 gcc 16.2.0, from a copy of the branch's tracked files, one run each:
- `bash scripts/check_all.sh`: before the merge of the WNR4 code unit it stopped at `check_repo.py`, on the `wnr4.h` error of section 4. After the merge: `all checks passed`, with `mirror ok` and the new `test_wex_wnr4` and `test_v4_wex_crc_policy` among the steps.
- `bash libwex/scripts/test_libwex.sh`: `ALL SUITES PASSED` (4 tests skipped by the suite itself).
- `bash scripts/build_cpu_check.sh`: `WNR3 CPU check passed`, with `test_wex_wnr4: WNR4-MX records of a WEX4 container decode to their slabs on the CPU in the strict and the pre-bit form` and `v4 wex crc policy: ... ok`.
- `nvcc --threads 0 -c` of `c/tools/wex_cuda_bridge.cu` and `c/tests/test_wex_nr3_gpu.cu` (`-O3 -std=c++17 -Xcompiler=/O2,/EHsc`, MSVC 2022 Build Tools): `sm_61` and `sm_120` under CUDA 12.9, `sm_120` under CUDA 13.5: all compile, so the `../third_party/wnr4/` includes resolve.
- `test_wex_nr3_gpu` (CUDA 12.9 `sm_61` build) on the GTX 1080 Ti with the helper built from `c/tools/wex_cuda_bridge.cu`: `helper ...: ABI 1, features 2047`, WNR3 synthetic records (`cz` 0 and 1) and WNR4 waves {1,2,3,6,8} on five entry points with mixed corrupt records equal to the CPU decode, thread churn 64 rounds with device memory grown 0 MiB, `ALL OK`.
- `bash wex4/fuzz/run.sh --replay`: with the synced files alone it **did not build**: `wex4/fuzz/fuzz_q38_wex.c` called `q38_wex_entry_ok` with 7 arguments where `c/qwen38_wex.h` now takes 8, its stand-in `Q38Int4Experts` lacked `nr4` and `nr4_i4`, and `wex4/fuzz/cuda_host.py` did not copy the `../third_party/wnr4/` headers the bridge includes; on `3cf2450` the same command passes. After the harness commit of this branch (`fix(fuzz): ...`, section 11 for what it leaves out): `fuzz replay passed`, every harness with "no crash and no failed oracle".

In WSL (Ubuntu 24.04, gcc 13.3.0, clang 18.1.3), on the same PC, from a copy of the tracked files after the harness commit, `PYTHON=python3`, one run each:
- `bash wex4/fuzz/run.sh --replay`: `fuzz replay passed`; again with the flags of the `linux-sanitizers` job (`WEX_CFLAGS="-g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=undefined"`): `fuzz replay passed`.
- `python3 -I wex4/fuzz/cuda_negative.py`: `negative control: 23 of 23 broken copies noticed`.
- `WEX_FUZZ_GPU_BUILD_ONLY=1 bash wex4/fuzz/run.sh --gpu`: `fuzz GPU build passed (not run: WEX_FUZZ_GPU_BUILD_ONLY is set)`.
- `bash scripts/check_all.sh` and `CC=clang bash scripts/check_all.sh`: `all checks passed`, with one compiler warning in a mirrored file (section 8).

Before the harness commit, `PYTHON=python3 bash scripts/build_cpu_check.sh` in the same WSL gave `WNR3 CPU check passed`, the two new tests included.

## 8. Source-tree issues for the owner

- `third_party/wnr4/VENDOR.txt` says every file there is a byte-for-byte copy and lists SHA-256 values from Wex-WRN2 `0631f75`. `wnr4.h` there is not that file any more: its SHA-256 is `fe36f2e8c8d39d6d9c3a378f6e4142c878ce70ac5ab8685e616655c899718bb6`, not the listed `0ad305b7...`; it has the specialised MX decode loop that the WNR4 code unit brings to `wnr4/wnr4.h`. And the vendored `tools/wnr4_cuda_bridge.cu` is still the `0631f75` file (its SHA-256 matches the listed `22788e65...`): it lacks the overflow checks of the record spans and the allocation-after-parse order that PR #84 put into `wnr4/tools/wnr4_cuda_bridge.cu` here.
- `glm53_wex.h` checks a record's SHA-256 on read only with `COLI_WEX_VERIFY=1`, also when `COLI_WEX_ROOT` pins the container. [WEX4-SPEC](../WEX4-SPEC.md) section 8.2 has a RAW or codec-8 record checked the first time a process reads it, and every record at its first read when a root is pinned; `inkling2/inkling_wex.h` at least turns the check on with a pin or mirrors (unless `COLI_WEX_VERIFY=0`). With `COLI_WEX_VERIFY=1`, `glm53_wex.h` hashes every read, not only the first. It has no unit test.
- `wex_decode.c` warns on Linux/macOS: `unused variable 'failed'` in `coli_wex_cuda_decode_batch_to_host_scratch` (the variable is used on Windows only). CONTRIBUTING asks for C99 without warnings under `-Wall -Wextra`.
- `wex4_tensors.h`, header comment (line 12 here): "No KAIRA engine calls this today". Out of date at `origin/master`: `st.h` includes it and calls `wex4_ts_open` and `wex4_ts_load_model`, and `glm53_wex.h` calls `wex4_ts_open` (line 241 here).
- `tests/fake_wex_cuda.c`, header comment: it lists features 1, 4, 16, 8 and 32, but `wex_cuda_helper_features()` returns 256 as well (line 30 here), and the file implements `wex_cuda_decode_batch_to_host_scratch`.

## 9. Owner decisions this sync rests on

Four choices are the owner's. Each says what this branch does until the owner decides.

**D1. The application's name in mirrored files.** `4bcbaad` replaced, in four files, comment lines that named the maintainer's application with neutral wording; those four rows are kept so that the sync does not undo it. The rule is applied to those four files only. Other mirrored files name the application, on `3cf2450` already and in rows this sync adds:
- on `3cf2450`: the helper's file name `kaira_wex_cuda.dll` in `c/wex_decode.c`, `c/wex_decode.h`, `c/qwen38_wex.h`, `c/tests/fake_wex_cuda.c`, `c/tests/test_qwen38_mxfp4.py`, `c/tests/test_v4_wex_nr3.c`, `c/tests/test_wex_nr3_gpu.cu` and `c/tests/test_wex_fast_decode.c` (one of the four kept files, line 667); the include guards `KAIRA_WEX4_H` (`c/wex4.h`) and `KAIRA_TESTS_WEX4_FIXTURE_H` (`c/tests/wex4_fixture.h`); "No KAIRA engine" in `c/wex4.h` line 18; paths and module names in `c/tools/repack_q38_mxfp4_wex.py` and `c/tools/repack_v4_wex.py`; and in `c/tools/wexio_probe.py`, another of the four kept files, its default paths and image names (lines 20 to 22 and 166 to 167);
- added by this sync: `c/wex4_tensors.h` line 12 ("No KAIRA engine calls this today") and its guard `KAIRA_WEX4_TENSORS_H` (lines 16, 17 and 148); the guard `KAIRA_TESTS_WNR4_FIXTURE_H` of `c/tests/wnr4_fixture.h` (lines 11 and 12); `c/inkling2/inkling_wex.h` lines 8, 10, 13 and 423 (the published `KairaCode/Kaira-WEX4-Experts` repository, the converter `kaira_wex_convert.py`, which is not in this repository (D4), and `kaira_wex_cuda.dll`); `c/glm53_wex.h` line 9 (`kaira_wex_cuda.dll`).

The options:
1. Mirror files keep the source tree's bytes, the application's name included. The four kept rows are re-synced and the repository is consistent.
2. This repository keeps neutral wording. Four kept rows do not give that: every file in the list above would need the same change, either in the source tree (then all rows stay identical) or here as more kept rows that differ from the source tree.

**D2. The WNR4 engine path in `c/`.** At `origin/master`, `c/wex_decode.c`, `c/wex_decode.h`, `c/qwen38_wex.h` and `c/tools/wex_cuda_bridge.cu` carry the source tree's WNR4 read path (codec 8: MX, I4, GG; helper features 64, 128, 512 and 1024). This branch takes it, so that `c/` is what the engines run. The other way is to keep those four files at their `3cf2450` bytes as kept rows, without WNR4 in the engine-side code here; the WNR4 tests and the new stores of section 3, which need that path, would then be left out too.

**D3. Where the WNR4 headers of `c/` come from.** The source files include `../third_party/wnr4/<file>`, and the mirror rule does not allow rewriting those lines here. This branch adds byte copies of the six headers under `c/third_party/wnr4/`, with `wnr4/` as the canonical copy and `check_repo.py` failing when the two differ. The other way is a change in the source tree, which would include the headers by a path that exists in this repository.

**D4. The application's converter `tools/kaira_wex_convert.py`.** It is left out (section 3): its progress events are the application's job protocol, and `wex4/` has this repository's converters. `c/inkling2/inkling_wex.h` line 10 names it, so with D4 open that reference points at a file that is not here. The options are to mirror it as it is, or to keep it out.

## 10. Text CONTRIBUTING needs (for the front-page unit)

- Rule 1, component list: "`c/` — engine-side WEX code (54 files in the colibri `c/` layout, mapped in `sync-map.tsv`; rule 1)."
- Rule 1, maintainer paragraph: the comparison runs as `python -I check_repo.py --source <TREE> --ref origin/master` (the committed tree of the fetched branch, never the working tree), and line 1 comes from `git -C <TREE> show -s --format='# source_commit %H %cs' origin/master`.
- Rule 1, new paragraph on kept rows: "A file that differs from the source tree on purpose keeps its row with a third column `kept: <reason>`; the check prints the reason as a warning. A source file that is deliberately not mirrored gets a comment line `# left out: src/colibri/c/<path>: <reason>` (a path ending in `/` covers a folder). After a sync, `--source` prints `mirror ok` with only kept and left-out warnings."
- Rule 1, third-party copies: "`c/third_party/wnr4/` holds copies of the six `wnr4/` headers that files of `c/` include by that path. `wnr4/` is canonical: change the file there and copy it; `check_repo.py` fails when a copy differs once the licence header is removed."
- Rule 1, wording: the rule the owner chooses for D1 (section 9), either "mirror files keep the source tree's bytes, the application's name included" (then the four kept rows are re-synced) or "this repository keeps neutral wording" (then every file that section 9 lists needs it, not only the four kept ones).
- Rule 2: `WEX_PRIVATE_NAMES` (comma list, set in the shell, never committed) adds names to the privacy check; `--commits` also checks commit messages.
- Counts to update in README.md and STATUS.md: 54 files under `c/`.

## 11. Not done here

- The WNR4 read paths of the synced files are not fuzzed. `wex4/fuzz/fuzz_q38_wex.c` does not attach a container with the WNR4 or WNR4-I4 header flag (it passes `nr4` = 0 to `q38_wex_entry_ok`; its stand-in `Q38Int4Experts` has the members `nr4` and `nr4_i4` that `c/qwen38_wex.h` sets), and the host copies of the WNR4 kernels that `wex4/fuzz/cuda_host.py` writes for `fuzz_wnr3_cuda.cpp` stop the harness if a record reaches them (their warp intrinsics are not emulated). Both are noted in `wex4/fuzz/README.md`.
- The three scratch checks of `c/tests/test_wex_nr3_gpu.cu` and the scratch status of `c/tests/fake_wex_cuda.c` (section 5) are not restored: the files are mirrors, and the fix belongs in the source tree.
- No engine was run and no number of speed or ratio is claimed by this sync.
