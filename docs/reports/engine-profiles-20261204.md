# Engine profiles and installed builds that read WEX containers (as recorded up to 2026-12-04)

> **Dated report**, written on 2026-12-04. It collects what the committed records of the maintainer's application tree say about the profiles that read a WEX container and about the installed engine builds, and where they disagree with this repository. It is not edited afterwards; what runs today is in [STATUS.md](../../STATUS.md). Nothing was run and no profile file was read for this report: only committed files.
>
> **Note of 2026-12-05.** The first version of this report left out two profiles whose K3 entry names a WEX container: `cybertiel-35b-wex` (`Q36_WEX4`) and `qwen38` (`COLI_WEX_PATH`). Their rows were added from the same sources; nothing else was changed.

## Sources

The application tree (`<TREE>`, not public) is read at commit `122ae377` unless another commit is named. Its install log is in Italian and is translated here.

| Id | Source | Date of the state it describes |
|---|---|---|
| K1 | `README.md` of `<TREE>`, section "Architecture & Configured Profiles" | 2026-11-29 (19 profiles; active profile `cybertiel-35b-wex`) |
| K2 | `docs/installazione-20261121.md` of `<TREE>` (the install log): the entry rebuilt from the files on 2026-11-27 (profile table of 29 profiles, active profile `cybertiel-35b-wex`), and the entries of 2026-11-28, "28/11 sera" and 2026-11-29 05:30 | 2026-11-27 to 2026-11-29; the log has no later entry |
| K3 | `src/host/flags-catalog.json` of `<TREE>`: one row per engine flag with its value in each profile, generated from the engine's profile file. Read at `750a1b01` (2026-11-24), `05826646` and `b78f33c6` (2026-11-28) and `3492e1cd` (2026-12-02, the version at `122ae377`) | the profile file when each commit was made |
| K4 | `docs/current-state.md` of `<TREE>`, the bullets on the profile catalogue and on WNR4-I4 | 2026-11-26 |
| R1 | [STATUS.md](../../STATUS.md) (last verified 2026-12-03) and [research/e2e-wnr4-20261203](../../research/e2e-wnr4-20261203/README.md) of this repository | 2026-12-03 |

## Profiles

| Profile | Engine (K3) | Container named by `COLI_WEX_PATH` (K3) | `COLI_WEX_ROOT` (K3) | `ctx` | Notes |
|---|---|---|---|---|---|
| `cybertiel-35b-wex` | `qwen36.exe` | `cyber_tiel_coder_35b_a3b_mtp.wex4`, named by `Q36_WEX4` (the qwen36 engine does not read `COLI_WEX_PATH`): a container of RAW records, the routed experts of a `UD-Q4_K_XL` GGUF ([published-containers-20261204.md](published-containers-20261204.md)) | `0aaecf2470b99e8e26f4fdaa954df0ee05711e2a6f7c89bddf67c8c73cefd950` | "256k ctx" (K1) | The active profile on 2026-11-27 (K2) and 2026-11-29 (K1). K3 also sets `COLI_WEX_WEIGHTS=62,38` and `COLI_WEX_EXTRA_MIRRORS` for it, and marks those two and `COLI_WEX_ROOT` `"read": false`, as flags that `qwen36.exe` does not read; `qwen36_gguf_wex4.h` of `<TREE>` at `122ae377` (mirrored as `c/qwen36_gguf_wex4.h`) reads all three. Which `qwen36.exe` build is installed is not recorded in K2 |
| `qwen38` | `qwen38.exe` | `q38_mxfp4.wex`: the WEX4 file of RAW records in production from 2026-11-11 (named so in `docs/piano-wex4-qwen38-quant-20261120.md` of `<TREE>`) | none set | 262144 (K1, the installed profile of 2026-11-27) | `COLI_WEX_WEIGHTS=25,75`, `COLI_WEX_STRIPE=1`, `COLI_WEX_EXTRA_MIRRORS` set, `Q38_EXPERT_INT4=0` (K3 at `3492e1cd`). Not the active profile |
| `v41gpu` | `deepseek_v4.exe` | at `750a1b01` (2026-11-24): `v4_flash_experts.nr3.wex` (WNR3-CZ); at `05826646`, `b78f33c6` and `3492e1cd` (2026-11-28 on): `v4_flash_experts.wnr4.wex` (WNR4-MX) | at `750a1b01`: `f0f78a84d040a3b336f3abef3cf8b0a36c649deb38586c813e94d35dea3beeb1`; at `05826646`: `75520a3b...` (the pre-bit WNR4-MX root); at `b78f33c6` and `3492e1cd`: `f98cddf3785851205ad2a13746700520a321189a6a57fc9acc1d371d5f8b7353` | 1048576 (K2); "1M ctx" (K1) | K1 calls it "REAP-192 GPU, 1M ctx; heat decay on by default since PR #130". **Disagreement:** R1 says that `v41gpu` reads WNR3-CZ with the root `f0f78a84...` pinned. That is the state of K3 at 2026-11-24; every catalogue of 2026-11-28 and later has the profile on the WNR4-MX file. The WNR3-CZ file is still published (see [published-containers-20261204.md](published-containers-20261204.md)) |
| `v41gpu-wnr4` | `deepseek_v4.exe` | `v4_flash_experts.wnr4.wex` | `f98cddf3...` (from `b78f33c6`; `75520a3b...` before) | 64000 (K2); "64k ctx" (K1) | K1: "WNR4-MX feature 64". First seen in the profile-file backup of 2026-11-24 18:31 (K2). Both V4.1 profiles set `COLI_WEX_GPU_DIRECT=2`, `V4_WEX_BATCH=1` and `COLI_WEX_WEIGHTS=38,62` (K3) |
| `qwen38-wnr4` | `qwen38.exe` (copy in `colibri-q38mx-wnr4`, K2) | `q38_mxfp4.wnr4.wex` | `ce8bca0d8a025c52aaa3a0da6f665567afef77f7a95627015c159457920ee3cf` (from `b78f33c6`; `68745b78...` at `05826646`) | 524288 (K1, K2) | `COLI_WEX_WEIGHTS=35,65`, `COLI_WEX_STRIPE=1`, `Q38_EXPERT_INT4=0` (K3); `Q38_SERVE_CTX_TARGET=57344` (K1). **Not in a committed source of `<TREE>`:** R1 says that the profile reads, since 2026-12-03, the `G=32` file with the root `bf8616b3...` pinned; K3 at `122ae377` still pins `ce8bca0d...`, the re-stamped `G=8` file ([wnr4-restamp-20261128.md](wnr4-restamp-20261128.md)) |
| `qwen38-int4g64` | `qwen38.exe` (copy in `colibri-q38mx`, K2) | at `05826646` and `b78f33c6`: `q38_int4g64_wnr4i4.wex` (WNR4-I4) | none set (K3 at `b78f33c6`) | 524288 (K1, K2) | `Q38_EXPERT_INT4=1` (K3 at `b78f33c6`); `Q38_SERVE_CTX_TARGET=16384` (K1). **Installed 2026-11-26** (K2: the `BUILD.txt` line "Installed 2026-11-26" of the `colibri-q38mx` folder, master `f5c7b9f`, `qwen38.exe` `2494d747`, `coli_cuda.dll` `3b3f6018`, `kaira_wex_cuda.dll` `0e826694` with helper feature 128; K4: verified on the RTX 5090 with the `G=4` container). The profile itself first appears in the profile-file backup of 2026-11-25 06:12 (K2). **It is not the active profile** (K1, K2). K1 (2026-11-29) still lists it; the catalogue regenerated on 2026-12-02 (`3492e1cd`) has no value for it in any flag, and no source says why |
| `glm53-flash-uncensored` | not recorded | not recorded | not recorded | not recorded | No committed file of `<TREE>` names this profile: it is not in K1's list, in K2 or in any version of K3 read here. Whether its profile sets `COLI_WEX_ROOT` or `COLI_WEX_VERIFY` is **not recorded** there. The profile name, the pinned root `f588c919...` and the container on drive E: come from R1 only. The one `glm53.exe` in the file listing of 2026-11-27 (K2) is dated 2026-10-06, and the entry of 2026-11-28 08:15 says that no profile of the profile file used it |

**Default profile.** No source names a default profile. The sources name the **active** profile: `cybertiel-35b-wex` on 2026-11-27 (K2) and on 2026-11-29 (K1), `inkling2mini` on 2026-11-26 (K4). The row `_default` of K3 is the engine used for a profile that has no engine of its own (`deepseek_v4.exe`), not a profile.

**`COLI_WEX_VERIFY`.** No version of K3 read here has a value for it in any profile. The `COLI_WEX_VERIFY=1` runs in K4 and in K1's verification table (13,131 SHA-256 reads, 0 errors, on the INT4-g64 container) are test runs, not a profile setting.

**WNR4-GG.** No profile reads a WNR4-GG container: no version of K3 names a `.wnr4gg` file in `COLI_WEX_PATH`, and the two IQ1_M profiles (`qwen38-iq1m`, `qwen38-udiq1m`) read GGUF files (K2, entries of 2026-11-22 and 2026-11-23). This agrees with [STATUS.md](../../STATUS.md) ("not in active engine profile").

## Installed engine builds (K2)

The builds are named by the first eight hex digits of the SHA-256 of the installed file, as K2 writes them. Arrows give the order of the replacements.

| Binary | Used by | 2026-11-27 23:04 to 23:39 (rebuilt from the files) | 2026-11-28, master `e0f8e301` (morning) and 08:15 | 2026-11-28 evening, master `800ee8c4` | 2026-11-29 05:30, master `dff02077` |
|---|---|---|---|---|---|
| `deepseek_v4.exe` | `v41gpu`, `v41gpu-wnr4` | `e06451b2` -> `7dad3ef6` | `9bce132f` | `7a515503` (built from `dab4b477`) | **`f64e6c0b`** |
| `coli_cuda_dsv4_dg.dll` | V4.1 profiles | **`ece41fb4`** | unchanged | not named | not named |
| `kaira_wex_cuda.dll` (folder `colibri-optimized`) | V4.1 profiles | `4758c38c` -> **`42d25b76`** (23:23) | unchanged | not named | not named |
| `qwen38.exe` | `qwen38-wnr4`, `qwen38-int4g64` | `3c823e19` -> `cadb03a0` | **`d5b15c99`** | not named | not named |
| `coli_cuda.dll` (qwen38 folders) | `qwen38-wnr4`, `qwen38-int4g64` | `e2c534b6` | `0fd601a8` -> `cdd0413e` | **`7bb1b6bd`** (built from `dab4b477`) | kept |
| `kaira_wex_cuda.dll` (folders `colibri-q38mx`, `colibri-q38mx-wnr4`) | `qwen38-wnr4`, `qwen38-int4g64` | **`4758c38c`** (8,700,416 B) | unchanged | not named | not named |

The bold value is the last one K2 records; where a later column says "unchanged", that is the earlier value it repeats. "Not named" means that the entry does not mention the file. On 2026-11-27 none of these builds had a `BUILD.txt` line (K2 rebuilt that entry from the files); the entries of 2026-11-28 and 2026-11-29 name the commit of each build. **After 2026-11-29 05:30 the install log has no entry**, so the engine builds behind [research/e2e-wnr4-20261203](../../research/e2e-wnr4-20261203/README.md) (the `G=32` Qwen3.8 file, the GLM-5.3 container, the new sampler and MTP paths) are **not recorded** in a committed file.
