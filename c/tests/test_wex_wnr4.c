/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* The WNR4-MX (WEX4 codec 8) read path the engines share, on the CPU with no model and no GPU:
 * tests/wnr4_fixture.h packs four small MXFP4 expert slabs into a WEX4 container, and this reads it the
 * way qwen38_wex.h (q38_wex4_manifest) and deepseek_v4.c (v4_wex4_load_manifest) do: wex4.h open,
 * WexEntry of each record, the WNM4 model through coli_wex_register_wnr4_model, the owner and
 * canonical-zero check (wex_nr3_owner_ok), then coli_wex_decode_record, whose bytes must be the slab
 * (with -0 as +0 for canonical-zero records).
 *
 * Each of the two record forms in both header forms: the strict one (required_features bit 0x4, and
 * bit 0x1 with VALUE_EXACT on canonical-zero records) and the pre-bit one (WEX4-SPEC 7.3.1: no bit, the
 * canonical-zero form only in the record's flag byte), which wex4.h refuses unless the caller sets
 * WEX4_LEGACY_WNR4_EXPERT. Then what must not be served: canonical-zero records under an index that
 * does not say so, a record with a changed byte, a record of another expert.
 *
 * test_wex_wnr4 DIR writes the four containers into DIR instead (wnr4-strict.wex4, wnr4-pre-bit.wex4 and their
 * -cz twins), for tests/test_wnr4_mx_pack.py: the re-stamp tool must turn each pre-bit file into its strict twin. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../compat.h"   /* setenv on Windows */
#define COLI_WEX_DECODE_API static inline
#include "../wex_decode.c"
#include "wnr4_fixture.h"

enum { N = 4, ROWS = 64, SCALE_COLS = 8 };
#define RAW (51u * ROWS * SCALE_COLS)   /* 26112 bytes: seven pages */

static unsigned char source[N * RAW], zeroed[N * RAW], decoded[N * RAW];
static int failures;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); failures++; } } while (0)

/* Open f (legacy: as a caller that reads pre-bit files) and serve every record as an engine does. Returns the
 * wex4_open status; served = records that decoded, each compared with expect; cz = the container's form. */
static int serve(const Wnr4Fixture *f, int legacy, const unsigned char *expect, int *served, int *cz) {
    Wex4Header h;
    Wex4View v;
    Wex4Blob blob;
    Wex4Record rec;
    uint32_t id = 0, flags = WEX_HEADER_WNR4;
    const size_t aligned = (size_t)wex4_align(RAW);
    unsigned char *slab = malloc(aligned);
    int rc;
    *served = *cz = 0;
    CHECK(slab && !wex4_parse_header(f->data, f->bytes, &h) && !h.legacy);
    if (legacy) h.legacy = WEX4_LEGACY_WNR4_EXPERT;
    rc = wex4_open(&h, f->data + h.index_offset, (size_t)wex4_align(h.index_bytes), &v);
    if (rc) { free(slab); return rc; }
    wex4_get_blob(&v, 0, &blob);
    CHECK(blob.kind == WEX4_BLOB_WNM4 && !coli_wex_register_wnr4_model(f->data + blob.offset, (size_t)blob.bytes, &id) &&
          id == blob.id && id == f->model_id);
    /* the canonical-zero form of the container: the hashed index when the file has the bit, the first record's own
     * flag byte when it is a pre-bit file */
    wex4_get_record(&v, 0, &rec);
    if (h.required & WEX4_REQ_WNR4_EXPERT ? rec.flags & WEX4_REC_VALUE_EXACT : f->data[rec.offset + 13u] & WNR4_FLAG_CZ)
        flags |= WEX_HEADER_CANONICAL_ZERO;
    *cz = (flags & WEX_HEADER_CANONICAL_ZERO) != 0;
    for (uint32_t r = 0; r < h.records; r++) {
        WexEntry e;
        size_t at;
        wex4_get_record(&v, r, &rec);
        CHECK(!wex4_expert_entry(&v, r, &e) && wex_entry_is_wnr4(&e) && e.file_offset == f->record_at[r]);
        at = wex_record_read_offset(&e);
        CHECK(at && at + e.total_bytes == aligned);
        memset(slab, 0xee, aligned);
        memcpy(slab + at, f->data + e.file_offset, e.total_bytes);
        if (!wex_nr3_owner_ok(&e, slab + at, rec.owner >> 16, rec.owner & 0xffffu, flags)) continue;
        if (coli_wex_decode_record(&e, slab, aligned)) continue;
        CHECK(!memcmp(slab, expect + (size_t)r * RAW, RAW));
        ++*served;
    }
    free(slab);
    return rc;
}

static void form(int cz, uint64_t required, const char *what) {
    const unsigned char *expect = cz ? zeroed : source;
    const int strict = required ? WEX4_OK : WEX4_E_EXPERT, before = failures;
    Wnr4Fixture f;
    int served, got_cz, rc;
    wnr4_fixture_build(&f, N, ROWS, SCALE_COLS, source, cz, required, decoded);
    CHECK(!memcmp(decoded, expect, sizeof decoded));
    rc = serve(&f, 0, expect, &served, &got_cz);
    CHECK(rc == strict && served == (required ? N : 0) && (!required || got_cz == cz));
    rc = serve(&f, 1, expect, &served, &got_cz);
    CHECK(rc == WEX4_OK && served == N && got_cz == cz);
    printf("%-4s %s: wex4.h %d, under WEX4_LEGACY_WNR4_EXPERT 0 with %d of %d records served\n",
           failures == before ? "ok" : "FAIL", what, strict, served, N);
    free(f.data);
}

int main(int argc, char **argv) {
    Wnr4Fixture f;
    int served, cz, before;
    setenv("COLI_WEX_CUDA_LIB", "0", 1);   /* the CPU decoder, also where a helper DLL is installed */
    wnr4_fixture_slabs(source, N, ROWS, SCALE_COLS, 20261127u);
    for (int k = 0; argc == 2 && k < 4; k++) {
        char path[1024];
        FILE *out;
        wnr4_fixture_build(&f, N, ROWS, SCALE_COLS, source, k & 1, k & 2 ? 0u : WEX4_REQ_WNR4_EXPERT | (uint64_t)(k & 1), NULL);
        snprintf(path, sizeof path, "%s/wnr4-%s%s.wex4", argv[1], k & 2 ? "pre-bit" : "strict", k & 1 ? "-cz" : "");
        out = fopen(path, "wb");
        if (!out || fwrite(f.data, 1, f.bytes, out) != f.bytes || fclose(out)) { perror(path); return 2; }
        free(f.data);
    }
    if (argc == 2) return 0;
    memcpy(zeroed, source, sizeof source);
    for (int i = 0; i < N; i++) CHECK(wex_nr3_canonical_zero(zeroed + (size_t)i * RAW + 3u * ROWS * SCALE_COLS, 48u * ROWS * SCALE_COLS) > 0);

    form(0, WEX4_REQ_WNR4_EXPERT, "strict (required 0x4)");
    form(1, WEX4_REQ_WNR4_EXPERT | WEX4_REQ_VALUE_EXACT, "strict canonical-zero (required 0x5, VALUE_EXACT)");
    form(0, 0, "pre-bit (required 0)");
    form(1, 0, "pre-bit canonical-zero (required 0, the form only in the record)");

    before = failures;
    /* canonical-zero records under a strict index that does not say so: no record is served */
    wnr4_fixture_build(&f, N, ROWS, SCALE_COLS, source, 1, WEX4_REQ_WNR4_EXPERT, NULL);
    CHECK(serve(&f, 0, zeroed, &served, &cz) == WEX4_OK && !cz && served == 0);
    free(f.data);
    /* and the reverse: VALUE_EXACT in the index, records that are not in that form */
    wnr4_fixture_build(&f, N, ROWS, SCALE_COLS, source, 0, WEX4_REQ_WNR4_EXPERT | WEX4_REQ_VALUE_EXACT, NULL);
    for (int i = 0; i < N; i++) f.data[f.entry_at[i] + 18u] |= WEX4_REC_VALUE_EXACT;
    wex4_fixture_reseal(f.data, f.root);
    CHECK(serve(&f, 0, source, &served, &cz) == WEX4_OK && cz && served == 0);
    free(f.data);
    /* a changed byte inside record 1 (the record's own lane hashes); record 2 naming another expert (the owner) */
    wnr4_fixture_build(&f, N, ROWS, SCALE_COLS, source, 0, WEX4_REQ_WNR4_EXPERT, NULL);
    f.data[f.record_at[1] + f.stored[1] / 2u] ^= 0x10u;
    CHECK(serve(&f, 0, source, &served, &cz) == WEX4_OK && served == N - 1);
    f.data[f.record_at[2] + 8u] ^= 1u;
    CHECK(serve(&f, 0, source, &served, &cz) == WEX4_OK && served == N - 2);
    free(f.data);
    printf("%-4s not served: canonical-zero records the index does not name, VALUE_EXACT over plain records, a changed "
           "record byte, a record of another expert\n", failures == before ? "ok" : "FAIL");
    if (failures) { fprintf(stderr, "test_wex_wnr4: %d FAILED\n", failures); return 1; }
    puts("test_wex_wnr4: WNR4-MX records of a WEX4 container decode to their slabs on the CPU in the strict and the pre-bit form");
    return 0;
}
