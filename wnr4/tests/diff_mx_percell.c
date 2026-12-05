/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */

/* Differential check of kind MX: the 32-lane path of wnr4_decode_tile against the per-cell loop it replaced
 * (the loop kind NV still uses), on valid and mutated records. Both decoders must return the same error bits,
 * byte-identical output for accepted records and the same partial output for refused ones.
 * Built by wnr4/tests/diff_mx_percell.sh from three compilations of this file: -DWNR4_DIFF_SIDE=old_decode
 * against the wnr4.h of the reference commit, -DWNR4_DIFF_SIDE=new_decode against wnr4/wnr4.h, and without
 * WNR4_DIFF_SIDE (the driver). wnr4.h is header-only and static, so each side keeps its own copy.
 * Usage: diff_mx_percell [mutations_per_geometry]   (default 300; exit 0 when nothing differs) */

#include "wnr4.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t old_decode(const unsigned char *, size_t, const Wnr4Geo *, const unsigned char *, size_t, uint32_t, unsigned char *);
uint32_t new_decode(const unsigned char *, size_t, const Wnr4Geo *, const unsigned char *, size_t, uint32_t, unsigned char *);

#ifdef WNR4_DIFF_SIDE
uint32_t WNR4_DIFF_SIDE(const unsigned char *blob, size_t mb, const Wnr4Geo *g, const unsigned char *rec, size_t n,
                        uint32_t owner, unsigned char *out) {
    Wnr4Model m;
    uint32_t e;
    if (wnr4_model_open(blob, mb, &m)) return 0xFFFFFFFFu;
    e = wnr4_decode(&m, g, rec, n, owner, out, 1);
    wnr4_model_free(&m);
    return e;
}
#else
static uint64_t rs = 0x243F6A8885A308D3ull;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }

int main(int argc, char **argv) {
    int iters = argc > 1 ? atoi(argv[1]) : 300, it, cfg, bad_err = 0, bad_out = 0, bad_partial = 0, valid = 0, mut = 0, acc = 0;
    static const uint32_t Gs[] = {1, 2, 7, 8, 32, 64};
    /* 96 geometries of random matrix sizes; the configuration index picks pb (1/5), CZ (off/on), G and a cell mix
     * with or without many ceil-gate blocks */
    for (cfg = 0; cfg < 96; cfg++) {
        uint32_t r0 = 1 + rnd() % 30, c0 = 1 + rnd() % 40, r1 = 1 + rnd() % 30, c1 = 1 + rnd() % 40;
        uint32_t sc[3] = {r0 * c0, r1 * c1, r0 * c0}, cols[3] = {c0, c1, c0}, so[3], wo[3], m, c, i;
        Wnr4Geo g;
        so[0] = 0; so[1] = sc[0]; so[2] = sc[0] + sc[1];
        wo[0] = so[2] + sc[2]; wo[1] = wo[0] + sc[0] * 16u; wo[2] = wo[1] + sc[1] * 16u;
        if (wnr4_geo(&g, 0, sc, cols, so, wo)) { printf("geo\n"); return 1; }
        uint32_t pb = (cfg & 1) ? 5u : 1u, cz = (cfg >> 1) & 1u, G = Gs[(cfg >> 2) % 6];
        unsigned char *src = calloc(g.raw, 1), *coded = malloc(g.raw), *o1 = malloc(g.raw), *o2 = malloc(g.raw), a[3];
        size_t cap = (size_t)g.raw * 3u + 65536u, mb = wnr4_model_bytes(0, pb);
        unsigned char *rec = malloc(cap), *bad = malloc(cap), *blob = malloc(mb);
        uint64_t *counts = calloc(wnr4_counts_words(0, pb), 8), mapped;
        Wnr4Model model;
        size_t n, used;
        uint32_t flags;
        if (!src || !coded || !o1 || !o2 || !rec || !bad || !blob || !counts) { printf("alloc\n"); return 1; }
        for (m = 0; m < 3u; m++) {
            for (i = 0; i < g.scount[m]; i++) src[g.soff[m] + i] = (unsigned char)(116u + rnd() % 9u);
            for (c = 0; c < g.cells[m]; c++) for (i = 0; i < 32u; i++) {
                uint32_t r = rnd() % 100u, v = r < 30 ? 0 : r < 55 ? 1 : r < 70 ? 2 : r < 80 ? 3 : r < 88 ? 4 : r < 93 ? 5 : r < 97 ? 6 : 7;
                if ((cfg >> 3) & 1u && c % 3u == 0u) v = (uint32_t[]){0, 2, 4, 6, 7}[rnd() % 5u];
                if (i == 31u && ((cfg >> 3) & 1u)) v = 7;
                src[g.woff[m] + c * 16u + i / 2u] |= (unsigned char)((v | (rnd() & 8u)) << ((i & 1u) * 4u));
            }
        }
        flags = wnr4_prepare(&g, src, coded, (int)cz, &mapped);
        for (m = 0; m < 3u; m++) a[m] = wnr4_anchor(coded + g.soff[m], g.scount[m]);
        wnr4_count(&g, coded, a, pb, counts);
        wnr4_model_build(0, pb, counts, blob);
        if (wnr4_model_open(blob, mb, &model)) { printf("model\n"); return 1; }
        n = wnr4_encode(&model, &g, coded, flags, 99u, G, rec, cap);
        if (!n) { printf("encode\n"); return 1; }
        used = n;
        while (used && !rec[used - 1]) used--;
        if (used <= 64u) { printf("record\n"); return 1; }
        /* it = -1: the valid record; then 1 to 3 random bit flips after the first 64 bytes of the record */
        for (it = -1; it < iters; it++) {
            uint32_t e1, e2;
            memcpy(bad, rec, n);
            if (it >= 0) {
                int k, f = 1 + (int)(rnd() % 3u);
                for (k = 0; k < f; k++) bad[64 + rnd() % (used - 64)] ^= (unsigned char)(1u << (rnd() % 8u));
                mut++;
            } else
                valid++;
            memset(o1, 0x5A, g.raw); memset(o2, 0x5A, g.raw);
            e1 = old_decode(blob, mb, &g, bad, n, 99u, o1);
            e2 = new_decode(blob, mb, &g, bad, n, 99u, o2);
            if (e1 != e2) { bad_err++; if (bad_err < 10) printf("cfg %d it %d: err old %u new %u\n", cfg, it, e1, e2); }
            else if (!e1) { acc++; if (memcmp(o1, o2, g.raw)) bad_out++; }
            else if (memcmp(o1, o2, g.raw)) bad_partial++;
        }
        wnr4_model_free(&model);
        free(src); free(coded); free(o1); free(o2); free(rec); free(bad); free(blob); free(counts);
    }
    printf("differential MX: %d valid + %d mutated decodes, %d accepted; err mismatches %d, accepted-output mismatches %d, "
           "partial-output differences on refused %d\n", valid, mut, acc, bad_err, bad_out, bad_partial);
    return bad_err || bad_out || bad_partial;
}
#endif
