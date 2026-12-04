/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* WEX4 tensors that are not expert records: the bytes of ONE tensor name out of a
 * container whose records are RAW (codec 0) or WBP1 (codec 6), which is what
 * `wex4/wex4_convert.py pack` writes from a safetensors checkpoint
 * (docs/WEX4-SPEC.md sections 4, 5.4 and 9). wex4.h does the validation and the
 * codecs and does no I/O, so the caller passes its own aligned reader, as the
 * engine loaders do (q38_wex_read in qwen38_wex.h, v4_wex_read_exact in deepseek_v4.c):
 * a record starts on a 4096-byte boundary and its stored size is a multiple of 4096,
 * so each record is one aligned read.
 *
 * No KAIRA engine calls this today: the stores that read containers serve expert
 * records (codec 0 or 5). This is the read path an engine needs to serve a WEX4 of
 * FP8 or float weights, which is what an FP8 checkpoint such as Sage-S2.1-Flash
 * packs to. See also c/tools/wex4_verify.c, which walks every record the same way. */
#ifndef KAIRA_WEX4_TENSORS_H
#define KAIRA_WEX4_TENSORS_H

/* Scratch sized for the biggest record a container may hold: the header gives it. */
#define WEX4_TS_MAX_DECODED WEX4_MAX_DECODED

typedef struct {
    const unsigned char *page, *index;
    Wex4Header h;
    Wex4View v;
    WexNr2Model model;          /* valid when nr3 is set: the container's WNM2 blob, opened */
    int nr3;                    /* 1: a WNR3 (codec 5) record can be decoded with `model` */
} Wex4Container;

/* read(fd, buf, n, off) returns 0 when it gave back all n bytes. */
typedef int (*Wex4Read)(int fd, void *buf, int64_t n, int64_t off);

/* Open a container: the header page and the index go through wex4_parse_header and
 * wex4_open, so every rule of the spec is checked before a byte of payload is read.
 * `pin`, when non-empty, is the 64-hex root the container must carry (COLI_WEX_ROOT).
 * `page` is WEX4_PAGE bytes and `index` wex4_align(index_bytes) bytes, both filled by
 * the caller's reader; the index buffer must stay alive while the view is used.
 * Returns 0, or the WEX4_E_* reason it refused. */
static inline int wex4_ts_open(const unsigned char *page, const unsigned char *index,
                               uint64_t file_bytes, const char *pin, Wex4Container *out) {
    if (!out) return WEX4_E_ARG;
    memset(out, 0, sizeof(*out));
    if (wex4_parse_header(page, file_bytes, &out->h)) return WEX4_E_HEADER;
    if (pin && *pin) {
        unsigned char want[32];
        unsigned int j;
        for (j = 0; j < 64u; j++) {
            char ch = pin[j];
            unsigned int nib = (ch >= '0' && ch <= '9') ? (unsigned int)(ch - '0')
                           : ((ch | 32) >= 'a' && (ch | 32) <= 'f' ? (unsigned int)((ch | 32) - 'a' + 10) : 255u);
            if (nib == 255u) return WEX4_E_HASH;
            want[j / 2u] = (unsigned char)((j & 1u) ? (want[j / 2u] | nib) : (nib << 4));
        }
        if (pin[64] != '\0' || memcmp(want, out->h.root, 32u)) return WEX4_E_HASH;
    }
    if (wex4_open(&out->h, index, (size_t)wex4_align(out->h.index_bytes), &out->v)) return WEX4_E_INDEX;
    out->page = page;
    out->index = index;
    return WEX4_OK;
}

/* Read and open the container's WNM2 model, so WNR3 (codec 5) records can be decoded.
 * `blobbuf` must hold wex4_align(blob_bytes) bytes and be page aligned: the blob sits at
 * a page multiple like every other payload part. A container with no WNR3 record needs no
 * blob and returns 0 with out->nr3 left at 0; one whose blob is missing, hashed wrong, or
 * failing wex_nr2_model_open is refused with the WEX4_E_* reason, because a record that
 * decodes against a broken table would hand the engine bytes from the wrong distribution.
 * Call this after wex4_ts_open on the same container. */
static inline int wex4_ts_load_model(Wex4Read read, int fd, Wex4Container *c,
                                     unsigned char *blobbuf) {
    Wex4Blob blob;
    uint64_t i, found = 0, at = 0;
    unsigned char digest[32];
    c->nr3 = 0;
    for (i = 0; i < c->v.h.records; i++) {
        Wex4Record r;
        wex4_get_record(&c->v, (uint32_t)i, &r);
        if (r.codec == WEX4_CODEC_WNR3) { found = 1; at = r.blob; break; }
    }
    if (!found) return WEX4_OK;
    if (!at) return WEX4_E_RECORD;                    /* wex4_open already refused this */
    wex4_get_blob(&c->v, (uint32_t)(at - 1u), &blob);
    if (blob.kind != WEX4_BLOB_WNM2 || blob.bytes != WEX_NR2_MODEL_BYTES) return WEX4_E_BLOB;
    for (i = 0; i < c->v.h.blobs; i++) {              /* one model per container, as the store does */
        Wex4Blob b;
        wex4_get_blob(&c->v, (uint32_t)i, &b);
        if (b.kind == WEX4_BLOB_WNM2 && i + 1u != at) return WEX4_E_BLOB;
    }
    if (read(fd, blobbuf, (int64_t)wex4_align(blob.bytes), (int64_t)blob.offset)) return WEX4_E_DATA;
    wex4_sha256(blobbuf, blob.bytes, digest);
    if (memcmp(digest, blob.sha, 32u)) return WEX4_E_HASH;
    if (wex_nr2_model_open(blobbuf, blob.bytes, &c->model)) return WEX4_E_BLOB;
    c->nr3 = 1;
    return WEX4_OK;
}

/* The bytes of `name` into dst (cap >= the tensor's nbytes). A tensor may sit inside a
 * group record (record_count 1, offset into it) or span several records (record_count
 * >= 2, tiled from its start). verify_sha also checks each record's SHA-256 as it is
 * read, the discipline the engine calls COLI_WEX_VERIFY for. scratch must hold
 * align(record stored) bytes and decoded at least max_decoded; the two may be the same
 * buffer only when the record is RAW. */
static inline int wex4_tensor_read(Wex4Read read, int fd, const Wex4Container *c,
                                   const char *name, size_t name_len,
                                   unsigned char *dst, size_t cap,
                                   unsigned char *stored, unsigned char *decoded,
                                   int verify_sha) {
    Wex4Tensor t;
    Wex4Record r;
    int64_t ti = wex4_find(&c->v, (const unsigned char *)name, name_len);
    uint64_t done = 0, k;
    if (ti < 0) return WEX4_E_ARG;
    wex4_get_tensor(&c->v, (uint32_t)ti, &t);
    if (t.nbytes > cap || !t.nbytes || t.record + t.record_count > c->h.records) return WEX4_E_ARG;
    for (k = 0; k < t.record_count; k++) {
        uint64_t at = t.record + k;
        uint64_t skip = k ? 0u : t.offset, give;
        wex4_get_record(&c->v, (uint32_t)at, &r);
        if (r.codec != WEX4_CODEC_RAW && r.codec != WEX4_CODEC_WBP1 &&
            (r.codec != WEX4_CODEC_WNR3 || !c->nr3)) return WEX4_E_UNSUPPORTED;
        if (r.decoded > WEX4_TS_MAX_DECODED || read(fd, stored, (int64_t)r.stored, (int64_t)r.offset))
            return WEX4_E_DATA;
        if (wex4_decode_record(&c->v, (uint32_t)at, stored, decoded,
                               c->nr3 ? &c->model : NULL, verify_sha)) return WEX4_E_DATA;
        if (skip >= r.decoded) return WEX4_E_DATA;
        give = r.decoded - skip;
        if (give > t.nbytes - done) give = t.nbytes - done;
        memcpy(dst + done, decoded + skip, (size_t)give);
        done += give;
    }
    return done == t.nbytes ? WEX4_OK : WEX4_E_DATA;
}

/* The tensor's declared size and dtype, so a caller can check the shape it expects
 * before asking for the bytes (dtype codes are wex4.h's, 1..22 the safetensors ones). */
static inline int wex4_tensor_info(const Wex4Container *c, const char *name, size_t name_len,
                                   uint64_t *nbytes, uint32_t *dtype, uint64_t *shape8) {
    Wex4Tensor t;
    int64_t ti = wex4_find(&c->v, (const unsigned char *)name, name_len);
    if (ti < 0) return WEX4_E_ARG;
    wex4_get_tensor(&c->v, (uint32_t)ti, &t);
    if (nbytes) *nbytes = t.nbytes;
    if (dtype) *dtype = t.dtype;
    if (shape8) memcpy(shape8, t.shape, sizeof t.shape);
    return WEX4_OK;
}

#endif /* KAIRA_WEX4_TENSORS_H */
