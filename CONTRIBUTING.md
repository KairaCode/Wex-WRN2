# Contributing

Seven rules, after a section for people new to the repository (updated 2026-12-04). The rules exist because the engine-side code under `c/` is also carried in other trees that must stay in step with it, and because the rest of this repository is read by people who were not there when the measurements were made.

## 0. Outside contributors

Thank you for looking. Most of this repository is specifications, reference codecs, a C99 SDK and conformance tests, so the most useful contributions are a reader or writer in another language that passes the conformance vectors, a bug found by them or by fuzzing, hardware I/O or GPU measurements, and a sentence of a specification that can be read two ways.

- **Where to start:** [docs/HELP-WANTED.md](docs/HELP-WANTED.md) lists concrete tasks, from running the hardware benchmarks to compression research, Vulkan/non-NVIDIA GPU decode, and independent implementations.
- **Open an issue first** for any change to a format (a field, a flag, a `required_features` bit, a codec, a validation rule) or to the public `libwex` C ABI: it changes what other readers or callers must do. A bug fix, test addition, or documentation fix can go straight to a pull request.
- **Repository components:**
  - `c/` — engine-side WEX code (54 files in the colibri `c/` layout, mapped in `sync-map.tsv`; rule 1), including copies of six `wnr4/` headers under `c/third_party/wnr4/`.
  - [wnr4/](wnr4/README.md) — WNR4 lossless record codec (codec 8: kinds `MX`, `NV`, `GG`, `I4`), C99 CPU reference headers, CUDA v2 decoders, ABI-6 helper bridge (`wnr4/tools/wnr4_cuda_bridge.cu`), and CPU/GPU tests.
  - [wex4/](wex4/README.md) — Python reference reader/writer (`wex4/wex4.py`), converter (`wex4/wex4_convert.py`: `pack` including `--experts raw|nr3|fp8|int4`, `--extra` and `--threads N`, `train`, `check`, `unpack` (with `--sha-only`), `upgrade`, `downgrade`), pre-bit re-stamper (`wex4/wex4_restamp.py`), GGUF converter (`wex4/gguf2wex4.py`), WNR4 container packers (`wex4/wnr4mx.py`, `wex4/wnr4gg.py`, `wex4/wnr4i4.py`), 159 conformance vectors ([wex4/vectors/](wex4/vectors/README.md)), and libFuzzer harnesses ([wex4/fuzz/](wex4/fuzz/README.md)).
  - [libwex/](libwex/README.md) — Single-NVMe-first C99 SDK (ABI v1: `wex_store.h`, `wex_loader.h`), L2 compressed-RAM sharded LRU cache, adaptive async I/O (`OVERLAPPED` / `io_uring` + `O_DIRECT` / `F_NOCACHE`), optional `libwex_cuda` GPU backend, `wex_cli.py`, `wex_mcp.py`, `pywex` Python bindings, and five ecosystem adapters (`colibri`, `ggml-wex`, `strata`, `hermes`, `lmstudio`).
  - [impl/go-wex4/](impl/go-wex4/README.md) and [impl/rust-wex4/](impl/rust-wex4/README.md) — independent WEX4 + WNR4 (all four kinds: `MX`, `NV`, `GG`, `I4`) readers (and Go writer/trainer) written from the specifications.
- **Set up.**
  - **Windows:** [MSYS2](https://www.msys2.org/) with the UCRT64 packages `mingw-w64-ucrt-x86_64-gcc`, `mingw-w64-ucrt-x86_64-libgomp` and `mingw-w64-ucrt-x86_64-python` (or that `gcc` on `PATH` from Git Bash), and `git`.
  - **Linux:** `gcc`, `python3`, `git`, and `export PYTHON=python3` (plus `g++` for fuzz replay and `clang` + `libomp-N-dev` for TSan/MSan).
  - **macOS:** Homebrew `gcc` (Xcode's `gcc` is Apple clang without OpenMP), `python3`, `git`, and `export PYTHON=python3 CC=gcc-15` (matching the Homebrew version); or Apple clang with Homebrew `libomp`, `CC=clang`, and the `WEX_OPENMP` line in [README.md](README.md#try-it-in-ten-minutes).
  - An x86-64 CPU with AVX2, or a 64-bit ARM CPU under Linux or macOS. Core CPU checks need no GPU, no model weights, and no Python package outside the standard library. Optional toolchains: Go 1.21+ (`impl/go-wex4/`), Rust/Cargo (`impl/rust-wex4/`), CUDA toolkit + MSVC on Windows (`wnr4/` and `libwex/` GPU tests), and `matplotlib` (regenerating charts).
- **Local verification commands.** Run the checks your change touches from the repository root:

```sh
# Repository self-check: relative Markdown links & anchors, c/ sync-map, SPDX headers, privacy
python -I check_repo.py --self-test
python -I check_repo.py
python -I check_repo.py --commits origin/main..HEAD   # verify GitHub noreply commit identity

# Core CPU C, Python, WEX1-4, and WNR3/WNR4 suite (must end with "all checks passed")
bash scripts/check_all.sh

# libwex SDK: all 6 CPU, adapter (colibri, ggml-wex), CLI/HTTP/IPC/MCP, and pywex/Strata/Hermes suites
bash libwex/scripts/test_libwex.sh

# Independent readers (159 conformance vectors + 23 non-EXPERT codec-8 test files)
bash impl/go-wex4/run.sh
bash impl/rust-wex4/run.sh

# Fuzz seed & custom-mutator replay (needs g++ for fuzz_wnr3_cuda)
bash wex4/fuzz/run.sh --replay

# Compile-only CUDA check, no GPU needed (needs nvcc; on Windows from a Visual Studio developer shell)
bash scripts/build_cuda_check.sh

# ThreadSanitizer and MemorySanitizer on C tests and Python ctypes libraries (Linux + clang)
bash scripts/sanitize_c.sh tsan
bash scripts/sanitize_c.sh msan
```

- **Optional GPU tests (not in CI).** With an NVIDIA GPU and the CUDA toolkit (on Windows MSVC hosts, always pass `-Xcompiler=/O2,/EHsc` so host-side parsing is optimised rather than `/Od`; see [wnr4/README.md](wnr4/README.md) and [libwex/README.md](libwex/README.md)):
  - `wnr4/tests/test_wnr4_gpu.cu` (WNR4-MX/NV CUDA v2 + ABI-6 bridge)
  - `wnr4/tests/test_wnr4_i4_gpu.cu` (WNR4-I4 CUDA v2 + ABI-6 bridge)
  - `wnr4/tests/test_wnr4_gg_gpu.cu` (WNR4-GG CUDA + ABI-6 bridge)
  - `libwex/tests/test_libwex_gpu.cu` (`libwex` CUDA device-fetch backend)
- **Regenerating charts.** Run `python scripts/make_charts.py` (requires `matplotlib`; omit `-I` if `matplotlib` is installed in the user site) to rebuild the light and dark PNGs under `assets/charts/`. Never change a measured number in `scripts/make_charts.py` without updating its source table in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) in the same commit.
- **CI structure.** Two workflows run on GitHub Actions (details in [scripts/README.md](scripts/README.md); the local runs behind the changes of 2026-12-04 in [docs/reports/ci-coverage-checks-20261204.md](docs/reports/ci-coverage-checks-20261204.md)):
  - **`.github/workflows/ci.yml`** runs a fast `changes` path-filter job and an always-on `repo-check` job (links, mirror, SPDX, privacy, and the `--commits` check of the addresses and messages) on every pull request and push. Pull requests touching only docs, `libwex/`, Go, or Rust skip unrelated heavy jobs (a change under `impl/go-wex4/` also runs the Rust reader, whose differential builds the Go reader); pushes to `main` and manual runs execute the full matrix:
    - Core CPU checks, fuzz replay, and read-path smoke runs: `linux`, `linux-arm` (NEON + scalar + clang), `linux-arm-sve` (SVE + QEMU 256/512/2048-bit), `linux-clang`, `macos` (Homebrew GCC), `macos-clang` (Apple clang + `libomp`), `windows` (MSYS2 UCRT64 + `bench/bench.py --quick`).
    - Sanitizers: `linux-sanitizers` (ASan/UBSan), `linux-arm-sanitizers` and `linux-arm-sanitizers-replay` (split in parallel), `macos-clang-sanitizers`, `linux-tsan`, `linux-msan`.
    - Independent readers: `go-reader` (vectors + reference writer cross-check) and `rust-reader` (vectors + 7,000 WEX4 and 2,000 codec-8 differential fuzz runs against C, Python, and Go); both take Go from `actions/setup-go`, pinned by commit.
    - `libwex` SDK matrix: `libwex` across `ubuntu-24.04`, `ubuntu-24.04-arm`, `macos-15`, and `windows-2022`, with a CMake build and `ctest` on `windows-2022` (MSVC) and `ubuntu-24.04`.
    - `cuda-build`: `scripts/build_cuda_check.sh` in the `nvidia/cuda:12.9.1-devel-ubuntu24.04` container (pinned by digest), compile only (`nvcc --threads 0 -Werror all-warnings`, `sm_61`, `sm_86`, `sm_120`); nothing runs on a GPU in CI.
    - Manual (`workflow_dispatch`) opt-in jobs: `linux-vulkan`, `colibri-headers`, and input-gated `linux-io-bench`, `arm-speed`, `macos-io-bench`, `linux-vulkan-newmesa`.
  - **`.github/workflows/fuzz.yml`** runs coverage-guided libFuzzer (`libfuzzer`, `libfuzzer-arm`, `libfuzzer-macos`; seven harnesses in eight runs, `fuzz_libwex_open` among them since 2026-12-04) on pushes to `main`, manual dispatches, and pull requests touching `c/**`, `wnr4/**`, `wex4/**`, `libwex/**`, `fixtures/**`, or `impl/go-wex4/testdata/**`.
  - Together, a full pull request runs 25 CI jobs across four platforms (12 Linux x86-64, 6 Linux arm64, 5 macOS arm64, 2 Windows x86-64), as `ci_jobs()` of `scripts/make_charts.py` counts them from the two workflow files.
- **Style.** C99 that builds without warnings under `-Wall -Wextra`; Python 3 standard library only, run with `python -I` (except `scripts/make_charts.py`, which uses `matplotlib`); plain English in the pages, with numbers stated as rule 5 says. Add no third-party dependency to runtime or test code.
- **Format change checklist.** Any change to a container or record format must include, in the same pull request:
  1. The specification diff ([docs/WEX4-SPEC.md](docs/WEX4-SPEC.md), [docs/WNR3-SPEC.md](docs/WNR3-SPEC.md), or [docs/WNR4-SPEC.md](docs/WNR4-SPEC.md)), including `required_features` bit rules whenever existing readers must refuse the new form (bit 0 `0x1` = `VALUE_EXACT`, bit 1 `0x2` reserved/unassigned, bit 2 `0x4` = `WNR4_EXPERT`).
  2. New or updated files in [wex4/vectors/](wex4/vectors/README.md) with their `MANIFEST.tsv` rows (and `wex4/vectors/README.md` if counts or descriptions change).
  3. Matching changes across the reference readers (`c/wex4.h`, `wex4/wex4_tools.c`, `wex4/wex4.py`) and the independent Go (`impl/go-wex4/`) and Rust (`impl/rust-wex4/`) readers.
  4. `libwex` ABI stability check: keep `libwex/include/wex_store.h` ABI v1 backward-compatible (or explicitly bump the ABI version with justification) and pass `bash libwex/scripts/test_libwex.sh`.
  5. A [CHANGELOG.md](CHANGELOG.md) entry (and a [STATUS.md](STATUS.md) update if production changes).
- **`c/` is engine code** (rule 1): a pull request may change it like any other folder; run the CPU tests and describe in the pull request what engine behaviour the change touches.
- **Sign-off**: rule 7.
- **Conduct**: [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), the Contributor Covenant 2.1.

## 1. `c/` is this repository's engine-side code

`c/` holds the engine-side WEX code: format headers, decoders, the expert store, the tools and their tests, in the colibri `c/` layout. Pull requests may change it normally. The same files are also carried in the maintainer's application tree (under `src/colibri/c/`) and are being integrated upstream into [colibri](https://github.com/JustVugg/colibri) (`dev` branch); the maintainer keeps those copies in step with this one. Nothing else goes into `c/`: code that is only used here belongs in `scripts/`, `wex4/`, `wnr4/`, or `libwex/` (`archive/` takes no new code). Every file under `c/` carries the licence header of rule 7 and has a row in `sync-map.tsv`; a new file gets a row `c/<path><TAB>src/colibri/c/<path>` and a `git add` (the check reads tracked files only). A deleted file loses its row; the check then lists the Markdown links to it, and `git grep -n <file name> -- scripts wex4 wnr4 libwex archive integration impl bench .github` finds the scripts that build it.

**Maintainer only: comparing `c/` with another tree.** `python -I check_repo.py --source <TREE> --ref origin/master` compares every row of `sync-map.tsv` with `<ref>:src/colibri/c/<path>` of a git checkout `<TREE>` (the committed bytes of the fetched branch, never the working tree, after removing this repository's licence header when the other tree lacks it), lists format files there that have no row, and checks that line 1 of `sync-map.tsv`, `# source_commit <full sha> <YYYY-MM-DD>` (single spaces, the date of that commit), names a commit of `<TREE>` whose files are the ones of `<ref>`. `git -C <TREE> show -s --format='# source_commit %H %cs' origin/master` prints that line. When copying a file from another tree, take the committed file, not the working tree: in Git Bash, `git -C <TREE> show origin/master:src/colibri/c/<path> > c/<path>` (not in PowerShell, whose `>` re-encodes the bytes), then put back the licence header the file had (a file that had none gets the two lines of rule 7). `.gitattributes` (`* -text`) keeps the bytes as they are; leave it alone.

- **Kept rows.** A file that differs from the other tree on purpose keeps its row with a third column `kept: <reason>`; with `--source` the check prints the reason as a warning, and warns again when the file no longer differs, so that the column is dropped. Any other third column is refused.
- **Left-out files.** A file of the other tree that looks like format code and is deliberately not mirrored gets a comment line `# left out: src/colibri/c/<path>: <reason>` in `sync-map.tsv` (a path ending in `/` covers a folder); the check prints the reason instead of a bare "not mirrored" warning. After a sync, `--source` prints `mirror ok` with only kept and left-out warnings.
- **Copies of `wnr4/`.** `c/third_party/wnr4/` holds copies of the six `wnr4/` headers that files of `c/` include by that path. `wnr4/` is canonical: change the file there and copy it. `check_repo.py` fails, always and not only with `--source`, when a copy is not the bytes of its `wnr4/` file once the licence header is removed.
- **Wording of mirror files.** Four files (`c/tests/test_wex_fast_decode.c`, `c/tools/wex_palette.py`, `c/tools/wexio_probe.py`, `c/wex_neural_rans.h`) keep this repository's neutral wording where the other tree names the maintainer's application; they are kept rows with that reason. Whether mirror files should keep the other tree's bytes, the application's name included, or this neutral wording, is an owner decision still open; until it is made, those four rows stay kept ([docs/reports/c-mirror-sync-20261204.md](docs/reports/c-mirror-sync-20261204.md), sections 2 and 9).

After a sync, run `bash scripts/check_all.sh`, `bash libwex/scripts/test_libwex.sh`, the fuzz replay `bash wex4/fuzz/run.sh --replay`, `python3 -I wex4/fuzz/cuda_negative.py` and the compile-only CUDA check `bash scripts/build_cuda_check.sh` (where `nvcc` is installed): the harnesses of `wex4/fuzz/` build against the files of `c/` through stand-ins of the engine (`wex4/fuzz/engine/`) and a host copy of the CUDA sources (`wex4/fuzz/cuda_host.py`), so a sync that changes a signature, a struct member or an include of `c/` breaks them and not the CPU checks. Then update the counts in [README.md](README.md) and [STATUS.md](STATUS.md) when the number of files under `c/` changed, and add a [CHANGELOG.md](CHANGELOG.md) entry for a change of a format, a flag or a tool. The last sync, with the reasons of every kept and left-out file: [docs/reports/c-mirror-sync-20261204.md](docs/reports/c-mirror-sync-20261204.md).

Two paths are named in comments of files under `c/` and must keep resolving: `docs/NEXT-FORMAT-SPEC.md` (a stub; do not delete it) and `research/wnr3-5090-20261107/g0/t2_g0.py`.

## 2. Privacy

Nothing tracked may contain a real name (except the names of copyright holders and authors in licence notices, attribution notices and citations, which must stay), a personal e-mail address, a local user name, a real machine hostname, a quoted chat message, the id of a work session, a scratch or temp path, a private LAN IP, or a list of the programs running on the machine. That covers prose, scripts and raw logs alike. Describe machines by generic hardware (`RTX 5090`, `RTX 3070`, `Ryzen 9 7950X3D`) and write paths with placeholders:

| Placeholder | Stands for |
|---|---|
| `<TREE>` | a checkout of the maintainer's application tree (older logs write `<KAIRA>`) |
| `<worktree>` | a git worktree of that tree (older logs write `<KAIRA-WT>`) |
| `<Wex-WRN2>` | a checkout of this repository |
| `<SCRATCH>`, `<local scratch dir>` | a scratch folder named in a raw log |
| `<HOME>` | the user profile |
| `<TMP>` | any temporary folder |
| `<RESEARCH-PC>` | the working folder on the research PC |

Drive letters of the lab machine (`U:`, `C:`) are fine. In a shell script quote the placeholder (`'<TREE>'/lab`): bare, the shell reads it as a redirection. Commit with a GitHub noreply address (next paragraph). Before committing, and after `git add` (the check reads tracked files only), run `python -I check_repo.py`. A `privacy` line that says `FAIL` (a user-profile path, also inside a binary file; an e-mail address that is not a noreply one; an access token) fails the check and must be fixed. The other `privacy` lines are warnings and must stay at 0. They also run on the path of every tracked file, since a tracked path is public too. They look for scratch-folder words and identifiers of work sessions; session and temp paths; assistant and session words; a private IPv4 address (10.x, 172.16-31.x, 192.168.x); and the login name and machine name of whoever runs the check, both read from the environment at run time. `WEX_PRIVATE_NAMES`, a comma list set in the shell and never committed, adds more names to those two patterns (the other machines and logins of whoever runs the check). Five entries (covering eight known matches) are listed in `ALLOWED` in `check_repo.py`, each by a hash of its whole line, and are not counted: the trailer line of the three `engine-*` patches in `integration/` (byte copies of engine commits), one line of a third-party model card and a dump path in a frozen research script. A new exception needs an entry there, with its reason in a comment; `python -I check_repo.py --line-id FILE N` prints the hash of line N. Any change to an allowed line makes it warn again. The check does not look for real names, quoted messages or lists of programs: read your diff for them.

**Commit identity.** Every commit carries a GitHub noreply address as its author and as its committer, and no other address in its message (a `Signed-off-by` or `Co-authored-by` trailer included): a commit is public with everything in it, and the check of tracked files does not read it. Your address is `<ID>+<login>@users.noreply.github.com`; GitHub shows it under Settings > Emails once *Keep my email addresses private* is on. Turn on *Block command line pushes that expose my email* on the same page. Then, in your clone (or with `--global`, for every repository on the machine; a tool that commits for you reads the same setting):

```text
git config user.name "<login>"
git config user.email "<ID>+<login>@users.noreply.github.com"
```

`python -I check_repo.py --commits origin/main..HEAD` checks a branch before you push it: the addresses, and the privacy patterns above over every commit message (the `Co-Authored-By:` and `Signed-off-by:` lines that carry a noreply address are left out; a profile path or a token fails the commit, the other patterns warn, and only the pattern name is printed). CI (job `repo-check`) runs the same check on the commits of every pull request and fails it when one of them has another address; it names the commit and the field, never the address. To repair commits already made: `git commit --amend --reset-author --no-edit` for the last one, `git rebase -r origin/main --exec "git commit --amend --reset-author --no-edit"` for a whole branch, then `git push --force-with-lease`. One commit is written after every check of a pull request has run: the merge commit that GitHub makes when the pull request is merged on the web, whose author is the account that merges, with its noreply address only when *Keep my email addresses private* is on. CI checks that commit on the push to `main`, where it can only report it.

## 3. What does not go into the repository

Real containers and checkpoints never enter the repository (`*.wex` is git-ignored), nor do model weights of any kind, nor compiled binaries/libraries (`*.dll`, `*.so`, `*.dylib`, `*.exe`, `*.o`), nor third-party code or data whose licence is not compatible with Apache-2.0. What is tracked is small: the 59 KB `WNM2` models in `models/`, the tiny synthetic fixtures in `fixtures/`, the conformance vectors of [wex4/vectors/](wex4/vectors/README.md) (keep new vectors and embedded `WNM4` model blobs minimal; note that `WNM4` kind-1 NV blobs are ~6.5 MB uncompressed, so avoid adding redundant copies), the codec-8 test files in `impl/go-wex4/testdata/`, and the trigger files of the WEX4 security review. A file computed from real weights (a model table, a fixture, a sample) goes in only with a row in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) that names the checkpoint and its licence.

Upstream integration into colibri is done by the maintainer, not from pull requests here; `integration/upstream-561966ec-levelA.patch` is for a user's own colibri tree.

## 4. Adding a research run

1. One folder: `research/<topic>-YYYYMMDD/`, lower case with hyphens, the date the run started.
2. A `README.md` in it with: the **question**; the **setup** (machine, model, container form and drives, RAM budget, engine build with its commit, the command); the **result table**; the **limits** (what was not run, not repeated, not verified); the list of **raw files**.
3. Scripts and raw output go in as they are, UTF-8 encoded, with paths shortened to the placeholders of rule 2. No containers, no executables. `out/` folders and files such as `*.npz`, `*.dll`, `*.o` are git-ignored everywhere: `git status --ignored research/<run>` shows what `git add` skipped, and `git add -f` takes what belongs.
4. Add a row at the top of the table in [research/README.md](research/README.md), with the verdict copied from the run's README.
5. Add the result to [docs/BENCHMARKS.md](docs/BENCHMARKS.md) when another page quotes it, and update [STATUS.md](STATUS.md) only if what runs in production changed.

A committed run folder is frozen. A later correction is a dated note at the top of its README, or a new run; the numbers are not edited. The folders dated 2026-11-11 or earlier predate the README rule: their row in `research/README.md` gives their question, verdict and entry file instead. `research/wex4-qwen38/` has no date in its name; its row gives the date.

## 5. How results are stated

- A number carries its conditions: model, container form, drives, RAM budget, prompts x tokens, build.
- Say how many runs stand behind it: "one pair", "ABBA, 4 pairs", "one run each", "not repeated". Give an interval only when pairs stand behind it.
- Keep identity and speed apart: "tokens identical" or "logits bit-identical" is one statement, tok/s another.
- Say what was not checked, in the same place as the result.
- Keep the outcomes that went against the idea: "stays off", "not adopted", "not run".
- An estimate or a model's output is labelled as one, never written as a measurement.
- A number quoted on another page names the file it comes from. If it cannot be traced to a tracked log or file in this repository, state explicitly that it is reported without a tracked log (not verified here).

## 6. Where a page goes

| Kind | Where | Rule |
|---|---|---|
| Living page | `README.md`, `STATUS.md`, `CHANGELOG.md`, `SECURITY.md`, the folder READMEs (including `wex4/README.md`, `wnr4/README.md`, `libwex/README.md`, `impl/*/README.md`), and `docs/*.md` (index, architecture, glossary, benchmarks, integration guide, help wanted, WNR2 reference, WNR3, WEX4 and WNR4 specifications, the Vulkan design note) | says what is true today; edited whenever that changes. What runs in production is decided in [STATUS.md](STATUS.md); another page may repeat it only as a dated summary with a link to [STATUS.md](STATUS.md), and is corrected from it |
| Dated report | `docs/reports/<topic>-YYYYMMDD.md` (`.it.md` when Italian) | records one moment; not edited afterwards, except for a note on top that names what superseded it |
| Research run | `research/<topic>-YYYYMMDD/` | rule 4 |
| Translation | `docs/i18n/README.<lang>.md`, and the Italian summary at the end of `README.md` | a short summary of `README.md` with, at its top, the date of the English text it follows. `README.md` is the reference and wins where they differ. A translation that falls behind is corrected from `README.md`; until then its date says which README it follows |

New pages are written in English, except the translations of the row above. The Italian reports stay in Italian. New report names are lower case; the upper-case names given before 2026-11-13 (`WNR3-VERIFY.md`, `WNR3-PRODUCTION-20261110.md`, `QWEN38-MXFP4-20261111.md`) stay as they are, because frozen pages link them.

## 7. Licence and sign-off

**Inbound = outbound.** Every contribution is licensed under the Apache License 2.0, the licence of the repository (section 5 of [LICENSE](LICENSE)). There is no separate contributor agreement.

**Sign-off.** Every commit of a contribution from outside (anyone but the maintainer, who holds the copyright of their own commits) ends with a line

```text
Signed-off-by: Your Name <your e-mail>
```

(`git commit -s` writes it). With it you certify the [Developer Certificate of Origin 1.1](https://developercertificate.org/): you wrote the change, or you have the right to submit it under this licence. Sign off with your GitHub noreply address, the one of your commits (rule 2, "Commit identity"): CI refuses any other address in a commit message.

**Headers.** A new source file starts with two lines, in the comment syntax of its language:

```text
SPDX-License-Identifier: Apache-2.0
Copyright <year> <copyright holder>
```

A file derived from someone else's code keeps the notices it came with, names its source, and says who changed it and when (Apache-2.0 section 4(b)); a file derived from colibri is also added to the list in [NOTICE](NOTICE). Code or data under another licence goes in only when that licence is compatible with Apache-2.0, with a section in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) that holds its licence text. Under `research/`, frozen run folders are covered by the README's licence paragraph and need no headers, except files derived from third-party code.
