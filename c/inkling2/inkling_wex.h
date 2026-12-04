/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* SPDX-License-Identifier: Apache-2.0 */
/* WEX4 / WNR4-I4 routed-expert container reader for Inkling-2 (int4-g64 planar64).
 *
 * Supports both:
 *   - 4-tensor per expert records (nmat=2: gate_up_proj, down_proj, gate_up_proj.qs, down_proj.qs),
 *     as published in KairaCode/Kaira-WEX4-Experts (inkling2_mini_int4g64.wnr4i4.wex), and
 *   - 6-tensor per expert records (nmat=3: gate_proj, up_proj, down_proj + .qs),
 *     as produced by kaira_wex_convert.py --quant int4-g64|wnr4-i4.
 *
 * Supports WEX4_CODEC_RAW (0) and WEX4_CODEC_WNR4 (8, kind 3 / WNR4-I4), with automatic GPU
 * wave decoding via kaira_wex_cuda.dll (feature 128) and bit-exact CPU fallback (wnr4_i4.h).
 *
 * Environment variables:
 *   COLI_WEX_PATH          primary .wex container path
 *   COLI_WEX_ROOT          optional 64-hex SHA-256 header root pin (refused on mismatch)
 *   COLI_WEX_EXTRA_MIRRORS optional ';'/',' separated dirs holding identical copies of the file
 *   COLI_WEX_WEIGHTS       optional comma-separated read weights across primary + mirrors
 *   COLI_WEX_VERIFY        1: verify each record's SHA-256 on first read, 0: never. Unset: on
 *                          where COLI_WEX_ROOT pins the file or mirrors are read (a mirror is
 *                          accepted on its size and header page, nothing else checks its records)
 */
#ifndef COLI_INKLING_WEX_H
#define COLI_INKLING_WEX_H

#include "../wex4.h"
#include "../wex_decode.h"

#ifdef _WIN32
#include <io.h>
#endif

typedef struct InkWex {
    int fd[4];
    int nfd;
    int cut[4];
    int n_layers;
    int n_experts;
    uint32_t nmat;            /* 2 (gate_up + down) or 3 (gate + up + down) */
    uint32_t rows[3];
    uint32_t cols[3];
    uint32_t pairs;           /* 0 = planar64-v8 */
    uint64_t code13_bytes;    /* 2 * I * (D / 2) */
    uint64_t code2_bytes;     /* D * (I / 2) */
    uint64_t scale13_bytes;   /* 2 * I * (D / 64) * 4 */
    uint64_t scale2_bytes;    /* D * (I / 64) * 4 */
    uint64_t slab_bytes;      /* code13 + code2 + scale13 + scale2 */
    int nr4_i4;               /* 1 if any record uses WNR4-I4 (codec 8) */
    int verify;               /* COLI_WEX_VERIFY; unset: on with a pinned root or mirrors */
    uint64_t *rec_off;        /* [n_layers * n_experts] */
    uint32_t *rec_stored;     /* [n_layers * n_experts] */
    uint32_t *rec_owner;      /* [n_layers * n_experts] */
    uint8_t  *rec_codec;      /* [n_layers * n_experts] */
    uint8_t  *rec_sha;        /* [n_layers * n_experts * 32] (when verify) */
    uint8_t  *rec_seen;       /* [n_layers * n_experts] (when verify) */
    char root_hex[65];
} InkWex;

static int64_t ink_wex_fsize(int fd) {
#ifdef _WIN32
    return (int64_t)_filelengthi64(fd);
#else
    struct stat st;
    return fstat(fd, &st) == 0 ? (int64_t)st.st_size : -1;
#endif
}

static int ink_wex_pread(int fd, void *buf, size_t n, int64_t off) {
    unsigned char *p = (unsigned char *)buf;
    size_t got = 0;
    while (got < n) {
        ssize_t r = pread(fd, p + got, n - got, (off_t)(off + (int64_t)got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static int ink_wex_hex_eq(const char *a, const char *b) {
    for (int i = 0; i < 64; i++) {
        char ca = a[i], cb = b[i];
        if (!ca || !cb) return 0;
        if (ca >= 'A' && ca <= 'F') ca = (char)(ca - 'A' + 'a');
        if (cb >= 'A' && cb <= 'F') cb = (char)(cb - 'A' + 'a');
        if (ca != cb) return 0;
    }
    return a[64] == '\0' && b[64] == '\0';
}

static int ink_wex_parse_u32(const unsigned char *s, const unsigned char *end, int limit,
                             int *val_out, const unsigned char **next_out) {
    if (s >= end || *s < '0' || *s > '9') return -1;
    if (*s == '0' && s + 1 < end && s[1] >= '0' && s[1] <= '9') return -1;
    int64_t v = 0;
    while (s < end && *s >= '0' && *s <= '9') {
        v = v * 10 + (*s - '0');
        if (v >= limit) return -1;
        s++;
    }
    *val_out = (int)v;
    *next_out = s;
    return 0;
}

static int ink_wex_parse_expert_prefix(const unsigned char *name, size_t len, int n_layers, int n_experts,
                                       int *layer_out, int *expert_out, size_t *base_len_out) {
    static const char tag_l[] = ".layers.";
    static const char tag_e[] = ".mlp.experts.";
    const unsigned char *end = name + len;
    const unsigned char *p = NULL;
    if (len > 7 && !memcmp(name, "layers.", 7)) {
        p = name + 7;
    } else {
        for (size_t i = 0; i + sizeof(tag_l) - 1 < len; i++) {
            if (!memcmp(name + i, tag_l, sizeof(tag_l) - 1)) {
                p = name + i + sizeof(tag_l) - 1;
                break;
            }
        }
    }
    if (!p) return -1;
    int layer = 0, expert = 0;
    if (ink_wex_parse_u32(p, end, n_layers, &layer, &p)) return -1;
    if ((size_t)(end - p) <= sizeof(tag_e) - 1 || memcmp(p, tag_e, sizeof(tag_e) - 1)) return -1;
    p += sizeof(tag_e) - 1;
    if (ink_wex_parse_u32(p, end, n_experts, &expert, &p)) return -1;
    if (p >= end || *p != '.') return -1;
    *layer_out = layer;
    *expert_out = expert;
    *base_len_out = (size_t)(p - name);   /* up to "...mlp.experts.<E>" */
    return 0;
}

static int ink_wex_suffix_is(const unsigned char *name, size_t len, size_t base_len, const char *sfx) {
    size_t sl = strlen(sfx);
    return len == base_len + sl && !memcmp(name + base_len, sfx, sl);
}

static void ink_wex_refuse(const char *path, const char *why) {
    fprintf(stderr, "[inkling] WEX4 %s: %s -- refusing (unset COLI_WEX_PATH to use the checkpoint's experts)\n",
            path, why);
    exit(1);
}

static int ink_wex_attach(Model *m, int layer_begin, int layer_end) {
    const char *path = getenv("COLI_WEX_PATH");
    if (!path || !*path) return 0;
    const Cfg *c = &m->c;
    if (!c->v2) ink_wex_refuse(path, "WEX4 int4-g64 experts are supported for Inkling-2 models only");
    const int64_t D = c->hidden, I = c->moe_inter, E = c->n_experts;
    if (D % XF_BLOCK != 0 || I % XF_BLOCK != 0)
        ink_wex_refuse(path, "model hidden/intermediate size is not a multiple of 64");

    int fd = open(path, O_RDONLY | O_BINARY);
    if (fd < 0) ink_wex_refuse(path, "cannot be opened");
    int64_t fsize = ink_wex_fsize(fd);
    if (fsize < (int64_t)WEX4_PAGE) ink_wex_refuse(path, "file shorter than a WEX4 header page");

    unsigned char *page = (unsigned char *)malloc(WEX4_PAGE);
    if (!page) { fprintf(stderr, "OOM WEX4 header\n"); exit(1); }
    if (ink_wex_pread(fd, page, WEX4_PAGE, 0)) ink_wex_refuse(path, "cannot read header page");

    Wex4Header h;
    if (wex4_parse_header(page, (uint64_t)fsize, &h))
        ink_wex_refuse(path, "invalid WEX4 header (magic, version, file size, or header SHA-256)");

    char root_hex[65];
    for (int i = 0; i < 32; i++) snprintf(root_hex + i * 2, 3, "%02x", h.root[i]);
    const char *pin = getenv("COLI_WEX_ROOT");
    if (pin && *pin && !ink_wex_hex_eq(pin, root_hex)) {
        char why[220];
        snprintf(why, sizeof(why), "header root %.16s... does not match COLI_WEX_ROOT %.16s...", root_hex, pin);
        ink_wex_refuse(path, why);
    }

    size_t idx_len = (size_t)wex4_align(h.index_bytes);
    unsigned char *index = (unsigned char *)malloc(idx_len);
    if (!index) { fprintf(stderr, "OOM WEX4 index (%zu bytes)\n", idx_len); exit(1); }
    if (ink_wex_pread(fd, index, idx_len, (int64_t)h.index_offset))
        ink_wex_refuse(path, "cannot read WEX4 index");

    Wex4View v;
    int oerr = wex4_open(&h, index, idx_len, &v);
    if (oerr) ink_wex_refuse(path, "invalid WEX4 index (hash, layout, or range out of bounds)");

    InkWex *w = (InkWex *)calloc(1, sizeof(*w));
    if (!w) { fprintf(stderr, "OOM InkWex\n"); exit(1); }
    w->fd[0] = fd;
    w->nfd = 1;
    w->n_layers = c->n_layers;
    w->n_experts = c->n_experts;
    w->pairs = 0u;
    w->code13_bytes = (uint64_t)(2 * I) * (uint64_t)(D / 2);
    w->code2_bytes = (uint64_t)D * (uint64_t)(I / 2);
    w->scale13_bytes = (uint64_t)(2 * I) * (uint64_t)(D / XF_BLOCK) * 4u;
    w->scale2_bytes = (uint64_t)D * (uint64_t)(I / XF_BLOCK) * 4u;
    w->slab_bytes = w->code13_bytes + w->code2_bytes + w->scale13_bytes + w->scale2_bytes;
    memcpy(w->root_hex, root_hex, sizeof(w->root_hex));
    const char *venv = getenv("COLI_WEX_VERIFY"), *menv = getenv("COLI_WEX_EXTRA_MIRRORS");
    w->verify = venv && *venv ? atoi(venv) != 0 : (pin && *pin) || (menv && *menv);

    size_t total_slots = (size_t)c->n_layers * (size_t)c->n_experts;
    w->rec_off    = (uint64_t *)calloc(total_slots, sizeof(uint64_t));
    w->rec_stored = (uint32_t *)calloc(total_slots, sizeof(uint32_t));
    w->rec_owner  = (uint32_t *)calloc(total_slots, sizeof(uint32_t));
    w->rec_codec  = (uint8_t *)calloc(total_slots, sizeof(uint8_t));
    if (w->verify) {
        w->rec_sha  = (uint8_t *)calloc(total_slots, 32u);
        w->rec_seen = (uint8_t *)calloc(total_slots, 1u);
    }
    if (!w->rec_off || !w->rec_stored || !w->rec_owner || !w->rec_codec ||
        (w->verify && (!w->rec_sha || !w->rec_seen))) {
        fprintf(stderr, "OOM InkWex tables\n"); exit(1);
    }

    uint32_t model_blob = 0;
    for (uint32_t r = 0; r < h.records; r++) {
        Wex4Record rec;
        Wex4Tensor t0;
        wex4_get_record(&v, r, &rec);
        if (rec.tensor_count != 4u && rec.tensor_count != 6u) continue;
        if (rec.first_tensor + rec.tensor_count > h.tensors) ink_wex_refuse(path, "record tensor span out of bounds");
        wex4_get_tensor(&v, rec.first_tensor, &t0);
        int layer = 0, expert = 0;
        size_t base_len = 0;
        if (ink_wex_parse_expert_prefix(t0.name, t0.name_len, c->n_layers, c->n_experts, &layer, &expert, &base_len))
            continue;
        if (rec.codec != WEX4_CODEC_RAW && rec.codec != WEX4_CODEC_WNR4)
            ink_wex_refuse(path, "unsupported expert codec (expected RAW codec 0 or WNR4-I4 codec 8)");
        if (rec.decoded != w->slab_bytes)
            ink_wex_refuse(path, "expert decoded record size does not match model int4-g64 geometry");
        if (rec.stored == 0u || rec.stored > wex4_align(w->slab_bytes) + 65536u)
            ink_wex_refuse(path, "expert stored record size out of bounds");
        if (rec.codec == WEX4_CODEC_RAW && rec.stored != w->slab_bytes && rec.stored != wex4_align(w->slab_bytes))
            ink_wex_refuse(path, "RAW expert stored bytes do not match decoded slab bytes");

        uint32_t rec_nmat = (rec.tensor_count == 4u) ? 2u : 3u;
        if (w->nmat && w->nmat != rec_nmat)
            ink_wex_refuse(path, "mixed 4-tensor and 6-tensor expert records in one WEX4 container");
        w->nmat = rec_nmat;

        uint64_t at = 0;
        if (rec_nmat == 2u) {
            static const char *sfx_a[4] = { ".gate_up_proj", ".down_proj", ".gate_up_proj.qs", ".down_proj.qs" };
            static const char *sfx_b[4] = { ".gate_up_proj.weight", ".down_proj.weight", ".gate_up_proj.weight.qs", ".down_proj.weight.qs" };
            const uint64_t exp_r[4] = { (uint64_t)(2 * I), (uint64_t)D, (uint64_t)(2 * I), (uint64_t)D };
            const uint64_t exp_c[4] = { (uint64_t)(D / 2), (uint64_t)(I / 2), (uint64_t)(D / XF_BLOCK), (uint64_t)(I / XF_BLOCK) };
            const uint32_t exp_dt[4] = { WEX4_DT_U8, WEX4_DT_U8, 13u, 13u };
            for (uint32_t p = 0; p < 4u; p++) {
                Wex4Tensor t;
                wex4_get_tensor(&v, rec.first_tensor + p, &t);
                int name_ok = t.name_len > base_len && !memcmp(t.name, t0.name, base_len) &&
                              (ink_wex_suffix_is(t.name, t.name_len, base_len, sfx_a[p]) ||
                               ink_wex_suffix_is(t.name, t.name_len, base_len, sfx_b[p]));
                if (!name_ok || t.dtype != exp_dt[p] || t.rank != 2u ||
                    t.shape[0] != exp_r[p] || t.shape[1] != exp_c[p] ||
                    t.record_count != 1u || t.record != r || t.offset != at)
                    ink_wex_refuse(path, "4-tensor expert record layout mismatch (expected gate_up_proj, down_proj, .qs, .qs)");
                at += t.nbytes;
            }
        } else {
            static const char *sfx_a[6] = { ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight",
                                            ".gate_proj.weight.qs", ".up_proj.weight.qs", ".down_proj.weight.qs" };
            static const char *sfx_b[6] = { ".gate_proj", ".up_proj", ".down_proj",
                                            ".gate_proj.qs", ".up_proj.qs", ".down_proj.qs" };
            const uint64_t exp_r[6] = { (uint64_t)I, (uint64_t)I, (uint64_t)D, (uint64_t)I, (uint64_t)I, (uint64_t)D };
            const uint64_t exp_c[6] = { (uint64_t)(D / 2), (uint64_t)(D / 2), (uint64_t)(I / 2),
                                        (uint64_t)(D / XF_BLOCK), (uint64_t)(D / XF_BLOCK), (uint64_t)(I / XF_BLOCK) };
            const uint32_t exp_dt[6] = { WEX4_DT_U8, WEX4_DT_U8, WEX4_DT_U8, 13u, 13u, 13u };
            for (uint32_t p = 0; p < 6u; p++) {
                Wex4Tensor t;
                wex4_get_tensor(&v, rec.first_tensor + p, &t);
                int name_ok = t.name_len > base_len && !memcmp(t.name, t0.name, base_len) &&
                              (ink_wex_suffix_is(t.name, t.name_len, base_len, sfx_a[p]) ||
                               ink_wex_suffix_is(t.name, t.name_len, base_len, sfx_b[p]));
                if (!name_ok || t.dtype != exp_dt[p] || t.rank != 2u ||
                    t.shape[0] != exp_r[p] || t.shape[1] != exp_c[p] ||
                    t.record_count != 1u || t.record != r || t.offset != at)
                    ink_wex_refuse(path, "6-tensor expert record layout mismatch (expected gate/up/down + .qs)");
                at += t.nbytes;
            }
        }
        if (at != w->slab_bytes) ink_wex_refuse(path, "expert tensor byte sum does not match record size");

        if (rec.codec == WEX4_CODEC_WNR4) {
            if (!rec.blob || rec.blob > h.blobs) ink_wex_refuse(path, "WNR4-I4 record references invalid model blob");
            if (model_blob && model_blob != rec.blob) ink_wex_refuse(path, "WNR4-I4 container mixes multiple model blobs");
            model_blob = rec.blob;
            w->nr4_i4 = 1;
        }

        size_t slot = (size_t)layer * (size_t)c->n_experts + (size_t)expert;
        if (w->rec_stored[slot]) ink_wex_refuse(path, "duplicate expert record in WEX4 index");
        w->rec_off[slot]    = rec.offset;
        w->rec_stored[slot] = (uint32_t)rec.stored;
        w->rec_owner[slot]  = rec.owner;
        w->rec_codec[slot]  = (uint8_t)rec.codec;
        if (w->verify) memcpy(w->rec_sha + slot * 32u, rec.sha, 32u);
    }

    if (!w->nmat) ink_wex_refuse(path, "no matching Inkling-2 int4-g64 expert records found in container");
    if (w->nmat == 2u) {
        w->rows[0] = (uint32_t)(2 * I); w->cols[0] = (uint32_t)D;
        w->rows[1] = (uint32_t)D;       w->cols[1] = (uint32_t)I;
        w->rows[2] = 0u;                w->cols[2] = 0u;
    } else {
        w->rows[0] = (uint32_t)I; w->cols[0] = (uint32_t)D;
        w->rows[1] = (uint32_t)I; w->cols[1] = (uint32_t)D;
        w->rows[2] = (uint32_t)D; w->cols[2] = (uint32_t)I;
    }

    for (int l = layer_begin; l < layer_end; l++) {
        if (!c->sparse[l]) continue;
        for (int e = 0; e < E; e++) {
            size_t slot = (size_t)l * (size_t)E + (size_t)e;
            if (!w->rec_stored[slot]) {
                char why[160];
                snprintf(why, sizeof(why), "missing expert record for layer %d expert %d", l, e);
                ink_wex_refuse(path, why);
            }
        }
    }

    if (w->nr4_i4) {
        Wex4Blob blob;
        wex4_get_blob(&v, model_blob - 1u, &blob);
        if (blob.kind != WEX4_BLOB_WNM4 || blob.bytes != 196688u || !blob.id)
            ink_wex_refuse(path, "invalid WNM4-I4 model blob descriptor (expected kind 3, 196688 bytes)");
        size_t aligned = (size_t)wex4_align(blob.bytes);
        unsigned char *mbuf = (unsigned char *)malloc(aligned);
        if (!mbuf) { fprintf(stderr, "OOM WNM4-I4 model blob\n"); exit(1); }
        if (ink_wex_pread(fd, mbuf, aligned, (int64_t)blob.offset))
            ink_wex_refuse(path, "cannot read WNM4-I4 model blob");
        unsigned char digest[32];
        wex4_sha256(mbuf, (size_t)blob.bytes, digest);
        if (memcmp(digest, blob.sha, 32u))
            ink_wex_refuse(path, "WNM4-I4 model blob SHA-256 mismatch");
        for (size_t k = (size_t)blob.bytes; k < aligned; k++)
            if (mbuf[k]) ink_wex_refuse(path, "WNM4-I4 model blob has non-zero padding");
        uint32_t got_id = 0;
        if (coli_wex_register_wnr4_i4_model(mbuf, (size_t)blob.bytes, &got_id) || got_id != blob.id)
            ink_wex_refuse(path, "failed to register WNM4-I4 model blob");
        free(mbuf);
    }

    /* Optional identical mirrors on extra drives (COLI_WEX_EXTRA_MIRRORS). */
    const char *mlist = getenv("COLI_WEX_EXTRA_MIRRORS");
    if (mlist && *mlist) {
        const char *base = path + strlen(path);
        while (base > path && base[-1] != '/' && base[-1] != '\\') base--;
        char dirs[4096];
        snprintf(dirs, sizeof(dirs), "%s", mlist);
        for (char *dir = dirs, *next; dir && *dir && w->nfd < 4; dir = next) {
            char *sep = dir;
            while (*sep && *sep != ';' && *sep != ',') sep++;
            next = *sep ? sep + 1 : NULL;
            *sep = '\0';
            while (*dir == ' ') dir++;
            if (!*dir) continue;
            char mpath[8192];
            snprintf(mpath, sizeof(mpath), "%s/%s", dir, base);
            int mfd = open(mpath, O_RDONLY | O_BINARY);
            if (mfd < 0) { fprintf(stderr, "[inkling] WEX4 mirror %s cannot be opened; ignored\n", mpath); continue; }
            int64_t msize = ink_wex_fsize(mfd);
            unsigned char *mpage = (unsigned char *)malloc(WEX4_PAGE);
            int same = (msize == fsize && mpage && !ink_wex_pread(mfd, mpage, WEX4_PAGE, 0) &&
                        !memcmp(mpage, page, WEX4_PAGE));
            free(mpage);
            if (!same) {
                fprintf(stderr, "[inkling] WEX4 mirror %s differs from %s; ignored\n", mpath, path);
                close(mfd);
                continue;
            }
            w->fd[w->nfd++] = mfd;
            fprintf(stderr, "[inkling] WEX4 mirror active: %s\n", mpath);
        }
    }

    /* Drive read weights (COLI_WEX_WEIGHTS). */
    double wts[4] = { 1.0, 1.0, 1.0, 1.0 };
    const char *wenv = getenv("COLI_WEX_WEIGHTS");
    if (wenv && *wenv && w->nfd > 1) {
        char wb[128];
        snprintf(wb, sizeof(wb), "%s", wenv);
        double tmpw[4] = { 0, 0, 0, 0 };
        int k = 0, bad = 0;
        for (char *tok = strtok(wb, ", "); tok; tok = strtok(NULL, ", ")) {
            double val = atof(tok);
            if (k < 4 && val > 0.0) tmpw[k++] = val;
            else bad = 1;
        }
        if (!bad && k == w->nfd) {
            for (int i = 0; i < w->nfd; i++) wts[i] = tmpw[i];
        } else {
            fprintf(stderr, "[inkling] COLI_WEX_WEIGHTS=%s ignored: it takes %d positive weights, one for the file and "
                            "each active mirror; equal shares\n", wenv, w->nfd);
        }
    }
    double wsum = 0.0, acc = 0.0;
    for (int i = 0; i < w->nfd; i++) wsum += wts[i];
    for (int i = 0; i < w->nfd; i++) {
        acc += wts[i];
        w->cut[i] = (i == w->nfd - 1) ? 256 : (int)(256.0 * acc / wsum + 0.5);
    }

    free(page);
    free(index);

    m->wex = w;
    m->gx = 0;
    m->xq = 1;
    m->xg64 = 1;
    m->rb13 = D / 2;
    m->rb2 = I / 2;
    m->ns13 = 2 * I * (D / XF_BLOCK);
    m->ns2 = D * (I / XF_BLOCK);

    int gpu_ok = w->nr4_i4 ? coli_wex_cuda_nr4_i4_available() : 0;
    fprintf(stderr, "[inkling] WEX4 %s (%s, %u-mat, %d drive%s, root %.12s..., decode: %s%s)\n",
            path, w->nr4_i4 ? "WNR4-I4" : "INT4-g64 RAW", w->nmat,
            w->nfd, w->nfd == 1 ? "" : "s", w->root_hex,
            w->nr4_i4 ? (gpu_ok ? "CUDA kaira_wex_cuda.dll" : "CPU") : "direct",
            w->verify ? ", verify=on" : "");
    return 1;
}

/* A Model's container closed with it (the Segment adapter's engines come and go in one process). */
static void ink_wex_free(InkWex *w) {
    if (!w) return;
    for (int i = 0; i < w->nfd; i++) close(w->fd[i]);
    free(w->rec_off); free(w->rec_stored); free(w->rec_owner); free(w->rec_codec); free(w->rec_sha); free(w->rec_seen);
    free(w);
}

static void ink_wex_scatter(const InkWex *w, const unsigned char *slab, Slot *s) {
    memcpy(s->p13, slab, (size_t)w->code13_bytes);
    memcpy(s->p2,  slab + w->code13_bytes, (size_t)w->code2_bytes);
    memcpy(s->s13, slab + w->code13_bytes + w->code2_bytes, (size_t)w->scale13_bytes);
    memcpy(s->s2,  slab + w->code13_bytes + w->code2_bytes + w->scale13_bytes, (size_t)w->scale2_bytes);
    s->filled = 1;
}

static void ink_wex_fill_slots(Model *m, int layer, const int *layers, Slot **fill, int nfill) {
    InkWex *w = m->wex;
    if (!w || nfill < 1) return;
    const size_t slab_cap = (size_t)wex4_align(w->slab_bytes);
    const size_t rd_stride = slab_cap + 65536u;

    unsigned char *rd_pool = (unsigned char *)malloc((size_t)nfill * rd_stride);
    unsigned char *dec_pool = w->nr4_i4 ? (unsigned char *)malloc((size_t)nfill * slab_cap) : NULL;
    if (!rd_pool || (w->nr4_i4 && !dec_pool)) {
        fprintf(stderr, "OOM WEX4 slot fill (%d experts)\n", nfill);
        exit(1);
    }

    int io_err = 0, bad_j = -1;
    #pragma omp parallel for schedule(dynamic,1) if(nfill > 1)
    for (int j = 0; j < nfill; j++) {
        int L = layers ? layers[j] : layer;
        int E = (int)fill[j]->eid;
        size_t slot = (size_t)L * (size_t)w->n_experts + (size_t)E;
        uint32_t h = (uint32_t)slot * 2654435761u;
        int hv = (int)((h >> 16) & 255u), drv = 0;
        while (drv + 1 < w->nfd && hv >= w->cut[drv]) drv++;
        unsigned char *rb = rd_pool + (size_t)j * rd_stride;
        if (ink_wex_pread(w->fd[drv], rb, (size_t)w->rec_stored[slot], (int64_t)w->rec_off[slot])) {
            #pragma omp critical
            { if (!io_err) { io_err = 1; bad_j = j; } }
            continue;
        }
        if (w->verify && !__atomic_load_n(&w->rec_seen[slot], __ATOMIC_RELAXED)) {
            unsigned char digest[32];
            wex4_sha256(rb, (size_t)w->rec_stored[slot], digest);
            if (memcmp(digest, w->rec_sha + slot * 32u, 32u)) {
                #pragma omp critical
                { if (!io_err) { io_err = 2; bad_j = j; } }
                continue;
            }
            __atomic_store_n(&w->rec_seen[slot], 1u, __ATOMIC_RELAXED);
        }
    }
    if (io_err) {
        int L = layers ? layers[bad_j] : layer;
        int E = (int)fill[bad_j]->eid;
        fprintf(stderr, "[inkling] WEX4 %s for layer %d expert %d\n",
                io_err == 2 ? "SHA-256 verification failed (corrupt container)" : "read failed", L, E);
        exit(1);
    }

    /* Collect WNR4-I4 records (if any) and scatter RAW records immediately. */
    const unsigned char **wnr_recs = NULL;
    size_t *wnr_tots = NULL;
    uint32_t *wnr_owners = NULL;
    unsigned char **wnr_dsts = NULL;
    int *wnr_jobs = NULL;
    int *wnr_st = NULL;
    int k = 0;

    if (w->nr4_i4) {
        wnr_recs   = (const unsigned char **)malloc((size_t)nfill * sizeof(*wnr_recs));
        wnr_tots   = (size_t *)malloc((size_t)nfill * sizeof(*wnr_tots));
        wnr_owners = (uint32_t *)malloc((size_t)nfill * sizeof(*wnr_owners));
        wnr_dsts   = (unsigned char **)malloc((size_t)nfill * sizeof(*wnr_dsts));
        wnr_jobs   = (int *)malloc((size_t)nfill * sizeof(*wnr_jobs));
        wnr_st     = (int *)calloc((size_t)nfill, sizeof(*wnr_st));
        if (!wnr_recs || !wnr_tots || !wnr_owners || !wnr_dsts || !wnr_jobs || !wnr_st) {
            fprintf(stderr, "OOM WNR4-I4 decode batch\n"); exit(1);
        }
    }

    for (int j = 0; j < nfill; j++) {
        int L = layers ? layers[j] : layer;
        int E = (int)fill[j]->eid;
        size_t slot = (size_t)L * (size_t)w->n_experts + (size_t)E;
        unsigned char *rb = rd_pool + (size_t)j * rd_stride;
        if (w->rec_codec[slot] == WEX4_CODEC_RAW) {
            ink_wex_scatter(w, rb, fill[j]);
        } else {
            size_t tot = (size_t)w->rec_stored[slot];
            uint32_t owner = w->rec_owner[slot];
            if (tot < 64u || wex_read_u32_le(rb) != 0x34524e57u ||
                wex_read_u32_le(rb + 8u) != owner || rb[12u] != 3u || rb[13u] != 0u) {
                fprintf(stderr, "[inkling] WNR4-I4 record at layer %d expert %d header/owner mismatch (corrupt container)\n", L, E);
                exit(1);
            }
            wnr_recs[k] = rb;
            wnr_tots[k] = tot;
            wnr_owners[k] = owner;
            wnr_dsts[k] = dec_pool + (size_t)j * slab_cap;
            wnr_jobs[k] = j;
            k++;
        }
    }

    if (k > 0) {
        if (k > 1 && coli_wex_cuda_nr4_i4_available()) {
            int failed = coli_wex_decode_wnr4_i4_batch_to_host(
                k, w->nmat, w->rows, w->cols, w->pairs,
                wnr_recs, wnr_tots, wnr_owners, 0, wnr_dsts, wnr_st);
            if (failed) {
                for (int i = 0; i < k; i++) {
                    if (wnr_st[i]) {
                        int st = coli_wex_decode_wnr4_i4_record(
                            w->nmat, w->rows, w->cols, w->pairs,
                            wnr_recs[i], wnr_tots[i], wnr_owners[i], wnr_dsts[i], slab_cap);
                        if (st) {
                            int ji = wnr_jobs[i];
                            fprintf(stderr, "[inkling] WNR4-I4 decode failed for layer %d expert %lld (corrupt container)\n",
                                    layers ? layers[ji] : layer, (long long)fill[ji]->eid);
                            exit(1);
                        }
                    }
                }
            }
        } else {
            int dec_err = 0, bad_i = -1;
            #pragma omp parallel for schedule(dynamic,1) if(k > 1)
            for (int i = 0; i < k; i++) {
                int st = coli_wex_decode_wnr4_i4_record(
                    w->nmat, w->rows, w->cols, w->pairs,
                    wnr_recs[i], wnr_tots[i], wnr_owners[i], wnr_dsts[i], slab_cap);
                if (st) {
                    #pragma omp critical
                    { if (!dec_err) { dec_err = 1; bad_i = i; } }
                }
            }
            if (dec_err) {
                int ji = wnr_jobs[bad_i];
                fprintf(stderr, "[inkling] WNR4-I4 decode failed for layer %d expert %lld (corrupt container)\n",
                        layers ? layers[ji] : layer, (long long)fill[ji]->eid);
                exit(1);
            }
        }
        for (int i = 0; i < k; i++) {
            int ji = wnr_jobs[i];
            ink_wex_scatter(w, wnr_dsts[i], fill[ji]);
        }
    }

    free(wnr_recs); free(wnr_tots); free(wnr_owners); free(wnr_dsts); free(wnr_jobs); free(wnr_st);
    free(dec_pool);
    free(rd_pool);
}

static void ink_wex_fill_one(Model *m, int layer, Slot *s) {
    ink_wex_fill_slots(m, layer, NULL, &s, 1);
}

#endif /* COLI_INKLING_WEX_H */
