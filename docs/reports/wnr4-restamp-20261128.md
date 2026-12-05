# The two WNR4-MX containers re-stamped to strict WEX4 (2026-11-28)

> **Dated report**, written on 2026-12-04 from the records listed under "Sources". It records the re-stamp of the evening of 2026-11-28 and what happened to the two files up to 2026-12-03. It is not edited afterwards; what runs today is in [STATUS.md](../../STATUS.md). On the day this report was written, the note "Pre-bit WNR4 containers" of [STATUS.md](../../STATUS.md) (last verified 2026-12-03) still said that the two containers "have not been re-stamped"; the sources below show that they were.

## Sources

| Id | Source | What it gives |
|---|---|---|
| S1 | The maintainer's install log, `docs/installazione-20261121.md` of the application tree (`<TREE>`, commit `122ae377`, not public; Italian, translated here), entry "28/11 sera — master 800ee8c4 installato" | the re-stamp, the bits before and after, the first eight hex digits of the new roots, the profile and the upload |
| S2 | The application's flags catalogue, `src/host/flags-catalog.json` of `<TREE>`, commit `b78f33c6` of 2026-11-28 ("new roots of the re-stamped WNR4-MX containers"), also unchanged on this point at `122ae377` | the full roots now pinned for the profiles |
| S3 | [STATUS.md](../../STATUS.md), note "Pre-bit WNR4 containers" | the roots before the re-stamp, and the full roots that a dry run of `wex4/wex4_restamp.py` printed |
| S4 | The public file list of [KairaCode/Kaira-WEX4-Experts](https://huggingface.co/KairaCode/Kaira-WEX4-Experts), read on 2026-12-04 through the Hugging Face API, and the "Integrity" table of its model card ([published-containers-20261204.md](published-containers-20261204.md)) | the published sizes, dates and roots |
| S5 | [research/e2e-wnr4-20261203](../../research/e2e-wnr4-20261203/README.md) and its [results.json](../../research/e2e-wnr4-20261203/results.json) | the Qwen3.8 file that replaced the re-stamped one in production |
| S6 | [research/libwex-wnr4-20261202](../../research/libwex-wnr4-20261202/README.md) and its [results.json](../../research/libwex-wnr4-20261202/results.json); [docs/BENCHMARKS.md](../BENCHMARKS.md), WNR4 container table | the build of 2026-12-02 and the `G=8` ratios |

## What was done on 2026-11-28 (S1)

Both WNR4-MX containers were re-stamped with `wex4_restamp.py` (WEX4-SPEC section 7.3.1: it writes the header page and, when a record is in canonical-zero form, the index; no record byte is written. The V4.1 file has canonical-zero records, so its index was rewritten too; the Qwen3.8 file has none, so its index is unchanged, as the dry run printed ([STATUS.md](../../STATUS.md))). S1 says "records unchanged" ("record invariati") and that the copies on C: and on U: were re-stamped.

| Container | `required_features` | Root before (S3) | Root after |
|---|---|---|---|
| DeepSeek V4.1 REAP-192, WNR4-MX, 7,680 records, 122,872,295,424 B | `0x0` -> `0x5` | `75520a3b0a52f161a02cafebc94d57e58ef2c4ccfbff5b4ba637cc3d66252e30` | `f98cddf3785851205ad2a13746700520a321189a6a57fc9acc1d371d5f8b7353` |
| Qwen3.8-Flash-Next MXFP4, WNR4-MX `G=8`, 24,576 records, 56,847,855,616 B | `0x0` -> `0x4` | `68745b781dd947e57c4cacabe2c87e21bfa606559320cf3486ba87ee051d87b9` | `ce8bca0d8a025c52aaa3a0da6f665567afef77f7a95627015c159457920ee3cf` |

S1 writes the new roots as `f98cddf3...` and `ce8bca0d...`. The full values are the ones the dry run printed before the re-stamp (S3), the ones S2 pins and the ones in the "Integrity" table of the published model card (S4): the four sources agree. The byte counts are those of the published files (S4); a re-stamp does not change the size of a file.

The roots were then updated in the engine's profile file (a backup of it was kept) and in the flags catalogue (S1, S2). The two files were uploaded to Hugging Face with an updated model card, and the published Qwen3.8 INT4-g64 WNR4-I4 file was replaced in the same session: the `G=32` build went out and the `G=4` production build went in (S1). The listing of 2026-12-04 agrees (S4): `v41-reap/v4_flash_experts.wnr4.wex` and `qwen38-mxfp4/q38_experts.wnr4.wex` have their last commit on 2026-11-28 and the sizes above, and `qwen38-int4g64/qwen38_flash_next_int4g64.wnr4i4.wex` is 53,961,261,056 B, the size of the `G=4` build in [STATUS.md](../../STATUS.md).

**Not recorded.** S1 records no `wex4_verify` run on the re-stamped files; the model card says "header & root verified" for both, which is not a check of every record against the index. No engine run on the re-stamped files is recorded in S1 (its self-tests are of the application, not of a model).

## What happened to the files afterwards

**Qwen3.8 MXFP4: the re-stamped `G=8` file left production on 2026-12-03 (S5).** It was replaced by a WNR4-MX v2 build with `G=32`, `pb=5`, `required_features` `0x4`: 56,326,574,080 B, root `bf8616b3de951c76b402b8aecd1cd3328f2165e73bb8fc43f998f0e42fbc1466`, 0.8777 of 64,172,851,200 B decoded, 24,576/24,576 byte-exact, `wex4_verify` EXIT 0. As read on 2026-12-04 this file is not published: the published `q38_experts.wnr4.wex` is still the re-stamped `G=8` file (S4). No committed file of the application tree at `122ae377` names `bf8616b3`; its flags catalogue still pins `ce8bca0d...` for the profile `qwen38-wnr4` (S2). The profile change rests on S5 and [STATUS.md](../../STATUS.md) only.

**The build of 2026-12-02 is not the production file (S6).** `research/libwex-wnr4-20261202` converted the WEX4 RAW file (64,251,047,936 B) into a `G=32` `pb=5` build of 56,328,056,832 B, 0.8767 of WEX4 RAW, root `0e4c4601b28a95e2a78d6c4629beb66d8e1ca2336c346741bbb4756da434fcd4`. It is an earlier build, not the production file: the file put in production on 2026-12-03 has another size (56,326,574,080 B) and another root (S5). That difference is the only evidence; S6 calls the 2026-12-02 file a strict, byte-exact WEX4 + WNR4-MX v2 container and gives it no other role, and none of the sources says what became of it. The two ratios have different denominators:

| File | Bytes | of WEX4 RAW (64,251,047,936 B) | of decoded (64,172,851,200 B) | Source of the stated ratio |
|---|---:|---:|---:|---|
| `G=32` build of 2026-12-02, root `0e4c4601...` | 56,328,056,832 | **0.8767** | 0.8778 | S6 (of WEX4 RAW) |
| `G=32` production file of 2026-12-03, root `bf8616b3...` | 56,326,574,080 | 0.8767 | **0.8777** | S5 (of decoded) |
| `G=8`, re-stamped 2026-11-28, root `ce8bca0d...` | 56,847,855,616 | **0.885** | **0.886** | S6 ([docs/BENCHMARKS.md](../BENCHMARKS.md)) |

The bold ratio of each row is the one its source states; the others are arithmetic on the byte counts of the same row, done for this report (no file was read). Measured against the same denominator, the two `G=32` builds are within 1,482,752 B of each other, so the 0.8767 against 0.8777 that the pages quote is a change of denominator, not of the codec. The WEX4 RAW file is 78,196,736 B larger than the decoded bytes; the record padding of the RAW container is the likely reason, which was not checked.

**DeepSeek V4.1 REAP-192.** The re-stamped WNR4-MX file (`f98cddf3...`) is the published one (S4) and the one the flags catalogue pins for the profiles `v41gpu` and `v41gpu-wnr4` (S2). What each profile reads is in [engine-profiles-20261204.md](engine-profiles-20261204.md).
