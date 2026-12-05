# WNR4 kind MX: 32-lane CPU decode path vs the per-cell loop (2026-12-05)

> **Dated report (2026-12-05).** Records one run of a correctness check; not edited afterwards. What the code does today: [wnr4/README.md](../../wnr4/README.md).

**Question.** On 2026-12-04 the kind-MX block of `wnr4_decode_tile` in [wnr4/wnr4.h](../../wnr4/wnr4.h) was replaced by the engine's 32-lane loop (one loop over the lanes per nibble position). Does it give the same verdicts and the same bytes as the per-cell loop it replaced, including on corrupted records?

**Answer.** On this run, yes: no difference in error bits, in the output of accepted records, or in the partial output left by refused records, in two builds (AVX2 and scalar table search).

## Method

[wnr4/tests/diff_mx_percell.sh](../../wnr4/tests/diff_mx_percell.sh) builds [wnr4/tests/diff_mx_percell.c](../../wnr4/tests/diff_mx_percell.c) twice into one program: once against the `wnr4.h` of main 3cf2450 (the per-cell loop, taken from git history) and once against the `wnr4.h` of the branch under test. For each of 96 geometries (random matrix sizes; pb 1 or 5, CZ off or on, G in 1, 2, 7, 8, 32, 64, and a cell mix with or without many ceil-gate blocks, picked from the geometry index; fixed seed) it trains a model, encodes one record and decodes it with both sides: the valid record once, then the given number of mutated copies (1 to 3 random bit flips after the first 64 bytes). Both sides decode on one thread into buffers prefilled with the same byte. A run fails on any difference in the returned error bits, in the output of an accepted record, or in the output left by a refused record.

## Conditions

- Tree: branch `refresh/wnr4-libwex-code-20261204` with the fixes of 2026-12-05 (the `wnr4.h` under test has SHA-256 `fe36f2e8c8d39d6d9c3a378f6e4142c878ce70ac5ab8685e616655c899718bb6`; the reference `wnr4.h` of 3cf2450 has `0ad305b7a1fbc5e20029efbff9568d45acce84ad5908ae8eac7f7cfd9884dcdd`).
- Machine: AMD Ryzen 7 9700X, Windows, MSYS2 UCRT64 gcc 16.2.0 (Rev7).
- Builds: `-O2 -march=haswell` (AVX2 table search) and `-O2` with `WEX4_MARCH=` (scalar search); no OpenMP flag. One run each, 300 mutations per geometry.

## Result

| Build | Decodes (valid + mutated) | Accepted | Error-bit mismatches | Accepted-output mismatches | Partial-output differences on refused |
|---|---|---|---|---|---|
| `-O2 -march=haswell` | 96 + 28800 | 96 | 0 | 0 | 0 |
| `-O2` (scalar) | 96 + 28800 | 96 | 0 | 0 | 0 |

Output line of both runs: `differential MX: 96 valid + 28800 mutated decodes, 96 accepted; err mismatches 0, accepted-output mismatches 0, partial-output differences on refused 0`.

## Not checked

- No mutated record was accepted, so the comparison of accepted output covers only the 96 valid records; on the mutated ones it compares verdicts and partial output.
- One decode thread only; the OpenMP tile loop of `wnr4_decode` with more threads was not run here.
- Kind NV, the CUDA decoders and the other kinds are untouched by the change and not part of this check (their own tests: [wnr4/README.md](../../wnr4/README.md)).
- Speed: not measured.
