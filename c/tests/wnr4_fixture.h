/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* tests/wnr4_fixture.h -- a WEX4 container of WNR4 (codec 8, kind MX) expert records, built in memory the
 * way tools/wnr4_mx_pack.py lays it out: header page, index, one WNM4 blob (pb 1, trained on the slabs), then
 * one EXPERT record per expert of a single layer. `required` chooses the header form:
 *   0                                            a pre-bit file (WEX4-SPEC 7.3.1): no feature bit, no
 *                                                VALUE_EXACT; canonical zero only in a record's flag byte
 *   WEX4_REQ_WNR4_EXPERT                         the strict form, records not canonical-zero
 *   WEX4_REQ_WNR4_EXPERT | WEX4_REQ_VALUE_EXACT  the strict form of canonical-zero records (VALUE_EXACT set)
 * For tests only. */
#ifndef KAIRA_TESTS_WNR4_FIXTURE_H
#define KAIRA_TESTS_WNR4_FIXTURE_H
#include "../third_party/wnr4/wnr4.h"
#include "wex4_fixture.h"

enum { WNR4_FIXTURE_MAX = 8 };
typedef struct {
    unsigned char *data;                     /* the file (malloc) */
    size_t bytes;
    char root[65];
    uint32_t model_id;
    /* file offsets: the WNM4 blob, each record's 72-byte index entry (flags at +18), each record */
    size_t blob_at, entry_at[WNR4_FIXTURE_MAX], record_at[WNR4_FIXTURE_MAX], stored[WNR4_FIXTURE_MAX];
} Wnr4Fixture;

/* n slabs of 51 * rows * scale_cols bytes: scales, then FP4 nibbles that compress and hold -0 (sign on magnitude 0) */
static void wnr4_fixture_slabs(unsigned char *slabs, uint32_t n, uint32_t rows, uint32_t scale_cols, uint32_t seed) {
    static const unsigned char mag[16] = {0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 5, 7};
    const size_t S = (size_t)rows * scale_cols, raw = 51u * S;
    for (uint32_t i = 0; i < n; i++)
        for (size_t j = 0; j < raw; j++) {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            slabs[i * raw + j] = j < 3u * S ? (unsigned char)(119u + seed % 4u)
                : (unsigned char)((mag[seed & 15u] | ((seed >> 4) & (seed >> 5) & 8u)) |
                                  (mag[(seed >> 8) & 15u] | ((seed >> 12) & (seed >> 13) & 8u)) << 4);
        }
}

/* n <= 8 slabs of raw = 51 * rows * scale_cols bytes each: the scales of matrix m at m * S, its nibbles at
 * 3 * S + m * 16 * S (S = rows * scale_cols). cz: the records are coded in canonical-zero form. decoded (n * raw,
 * or NULL) gets what each record decodes to: the slab, with -0 nibbles as +0 under cz. */
static void wnr4_fixture_build(Wnr4Fixture *f, uint32_t n, uint32_t rows, uint32_t scale_cols, const unsigned char *slabs,
                               int cz, uint64_t required, unsigned char *decoded) {
    const uint32_t S = rows * scale_cols, W = 16u * S, raw = 3u * (S + W), G = 32u;
    const uint32_t scount[3] = {S, S, S}, scols[3] = {scale_cols, scale_cols, scale_cols};
    const uint32_t soff[3] = {0, S, 2u * S}, woff[3] = {3u * S, 3u * S + W, 3u * S + 2u * W};
    const size_t model_bytes = wnr4_model_bytes(WNR4_KIND_MX, 1u), cap = (size_t)wex4_align(raw) - WEX4_PAGE;
    const size_t name_bytes = (size_t)n * 36u;
    const size_t index_bytes = WEX4_BLOB_BYTES + (size_t)n * (WEX4_RECORD_BYTES + 6u * (WEX4_TENSOR_BYTES + 4u)) + name_bytes;
    const size_t index_span = (size_t)wex4_align(index_bytes);
    uint64_t *counts = calloc(wnr4_counts_words(WNR4_KIND_MX, 1u), sizeof(uint64_t));
    unsigned char *coded = malloc((size_t)n * raw), *blob = malloc(model_bytes), *records = calloc(n, cap), *back = malloc(raw);
    uint32_t flags[WNR4_FIXTURE_MAX];
    size_t at = 0, file;
    Wnr4Geo g;
    Wnr4Model model;
    assert(n && n <= WNR4_FIXTURE_MAX && counts && coded && blob && records && back);
    assert(!wnr4_geo(&g, WNR4_KIND_MX, scount, scols, soff, woff) && g.raw == raw);
    memset(f, 0, sizeof *f);
    for (uint32_t i = 0; i < n; i++) {
        unsigned char *c = coded + (size_t)i * raw, anchor[3];
        flags[i] = wnr4_prepare(&g, slabs + (size_t)i * raw, c, cz, NULL);
        assert(!(flags[i] & ~(WNR4_FLAG_CEIL_MASK | WNR4_FLAG_CZ)) && !(flags[i] & WNR4_FLAG_CZ) == !cz);
        for (int m = 0; m < 3; m++) anchor[m] = wnr4_anchor(c + g.soff[m], g.scount[m]);
        wnr4_count(&g, c, anchor, 1u, counts);
    }
    wnr4_model_build(WNR4_KIND_MX, 1u, counts, blob);
    assert(!wnr4_model_open(blob, model_bytes, &model));
    f->model_id = model.id;
    f->blob_at = WEX4_PAGE + index_span;
    file = f->blob_at + (size_t)wex4_align(model_bytes);
    for (uint32_t i = 0; i < n; i++) {
        f->stored[i] = wnr4_encode(&model, &g, coded + (size_t)i * raw, flags[i], i, G, records + (size_t)i * cap, cap);
        assert(f->stored[i] && !(f->stored[i] % WEX4_PAGE));
        assert(!wnr4_decode(&model, &g, records + (size_t)i * cap, f->stored[i], i, back, 1));
        if (!cz) assert(!memcmp(back, slabs + (size_t)i * raw, raw));
        if (decoded) memcpy(decoded + (size_t)i * raw, back, raw);
        f->record_at[i] = file;
        file += f->stored[i];
    }
    f->bytes = file;
    unsigned char *x = f->data = calloc(1, file);
    assert(x);
    memcpy(x + f->blob_at, blob, model_bytes);
    for (uint32_t i = 0; i < n; i++) memcpy(x + f->record_at[i], records + (size_t)i * cap, f->stored[i]);
    x += WEX4_PAGE;
#define WNR4F_PUT(value, type) do { type t_ = (type)(value); memcpy(x + at, &t_, sizeof t_); at += sizeof t_; } while (0)
    WNR4F_PUT(WEX4_BLOB_WNM4, uint32_t); WNR4F_PUT(model.id, uint32_t); WNR4F_PUT(f->blob_at, uint64_t); WNR4F_PUT(model_bytes, uint64_t);
    wex4_sha256(blob, model_bytes, x + at); at += 32u; WNR4F_PUT(0, uint64_t);
    for (uint32_t i = 0; i < n; i++) {
        f->entry_at[i] = WEX4_PAGE + at;
        WNR4F_PUT(f->record_at[i], uint64_t); WNR4F_PUT(f->stored[i], uint32_t); WNR4F_PUT(raw, uint32_t);
        WNR4F_PUT(WEX4_CODEC_WNR4, uint16_t);
        WNR4F_PUT(WEX4_REC_EXPERT | (cz && (required & WEX4_REQ_VALUE_EXACT) ? WEX4_REC_VALUE_EXACT : 0u), uint16_t);
        WNR4F_PUT(1, uint32_t); WNR4F_PUT(i, uint32_t); WNR4F_PUT(i * 6u, uint32_t); WNR4F_PUT(6, uint32_t);
        wex4_sha256(f->data + f->record_at[i], f->stored[i], x + at); at += 32u; WNR4F_PUT(0, uint32_t);
    }
    for (uint32_t t = 0; t < n * 6u; t++) {   /* e.<expert>.s0..s2 (scales), then .w0..w2 (nibbles) */
        const uint32_t m = t % 6u;
        WNR4F_PUT(t * 6u, uint32_t); WNR4F_PUT(6, uint16_t); WNR4F_PUT(m < 3u ? WEX4_DT_F8_E8M0 : WEX4_DT_U8, uint8_t); WNR4F_PUT(2, uint8_t);
        WNR4F_PUT(rows, uint64_t); WNR4F_PUT(m < 3u ? scale_cols : 16u * scale_cols, uint64_t);
        for (int d = 2; d < 8; d++) WNR4F_PUT(0, uint64_t);
        WNR4F_PUT(t / 6u, uint32_t); WNR4F_PUT(1, uint32_t);
        WNR4F_PUT(m < 3u ? soff[m] : woff[m - 3u], uint64_t); WNR4F_PUT(m < 3u ? S : W, uint64_t);
    }
    for (uint32_t t = 0; t < n * 6u; t++) WNR4F_PUT(t, uint32_t);   /* the names are already in order */
    for (uint32_t t = 0; t < n * 6u; t++) {
        const char name[6] = {'e', '.', (char)('0' + t / 6u), '.', t % 6u < 3u ? 's' : 'w', (char)('0' + t % 3u)};
        memcpy(x + at, name, 6u); at += 6u;
    }
    assert(at == index_bytes);
    x = f->data; at = 0;
    WNR4F_PUT(WEX4_MAGIC, uint32_t); WNR4F_PUT(4, uint16_t); WNR4F_PUT(0, uint16_t); WNR4F_PUT(required, uint64_t); WNR4F_PUT(0, uint64_t);
    WNR4F_PUT(file, uint64_t); WNR4F_PUT(WEX4_PAGE, uint64_t); WNR4F_PUT(index_bytes, uint64_t);
    WNR4F_PUT(1, uint32_t); WNR4F_PUT(n, uint32_t); WNR4F_PUT(n * 6u, uint32_t); WNR4F_PUT(1, uint32_t); WNR4F_PUT(n, uint32_t);
    WNR4F_PUT(raw, uint32_t); WNR4F_PUT(name_bytes, uint64_t); WNR4F_PUT(0, uint64_t); WNR4F_PUT((uint64_t)n * raw, uint64_t);
#undef WNR4F_PUT
    wex4_fixture_reseal(f->data, f->root);
    wnr4_model_free(&model);
    free(counts); free(coded); free(blob); free(records); free(back);
}
#endif
