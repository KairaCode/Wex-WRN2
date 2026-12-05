/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* Native WEX4 WNR4-I4 / RAW expert store for glm53.c.
 *
 * Reads routed int4-g64 experts from a WEX4 container named by COLI_WEX_PATH:
 *   - 4096-byte aligned O_DIRECT / FILE_FLAG_NO_BUFFERING single-read NVMe I/O
 *   - Optional multi-drive mirrors (COLI_WEX_EXTRA_MIRRORS + COLI_WEX_WEIGHTS)
 *   - Cryptographic header/index/COLI_WEX_ROOT + WNM4 blob SHA-256 validation
 *   - Batched RTX GPU WNR4-I4 decode via kaira_wex_cuda.dll (wex_decode.h)
 *     with automatic multi-threaded CPU AVX-512/AVX2 fallback
 *   - Zero-copy pairs=1 canonical slab layout matching glm53.c Slot::own
 */
#ifndef GLM53_WEX_H
#define GLM53_WEX_H

#include "wex_decode.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#define GLM53_WEX_MAX_DRIVES 8
#define GLM53_WEX_BATCH_MAX  32

typedef struct {
    uint64_t offset;
    uint32_t stored;
    uint32_t decoded;
    uint32_t owner;
    uint8_t  codec;
    uint8_t  sha[32];
} Glm53WexRec;

typedef struct {
    int on;
    int verify;
    int gpu_ok;
    int n_drives;
    int fds[GLM53_WEX_MAX_DRIVES];
#ifdef _WIN32
    HANDLE hdirect[GLM53_WEX_MAX_DRIVES];
#endif
    int weights[GLM53_WEX_MAX_DRIVES];
    int weight_sum;
    unsigned int rr_counter;

    uint32_t rows[3];
    uint32_t cols[3];
    uint32_t pairs;
    size_t   raw_bytes;
    uint32_t model_id;

    int n_layers;
    int n_experts;
    int first_dense;
    Glm53WexRec *map;   /* [n_layers * n_experts] */
    uint64_t file_bytes;
    uint64_t wnr4_recs;
    uint64_t raw_recs;

    /* Reusable 4096-aligned I/O scratch pool (eliminates per-batch VirtualAlloc/VirtualFree) */
    int pool_busy;
    void *pool_base[GLM53_WEX_BATCH_MAX];
    unsigned char *pool_buf[GLM53_WEX_BATCH_MAX];
    size_t pool_cap[GLM53_WEX_BATCH_MAX];
#ifdef _WIN32
    HANDLE pool_ev[GLM53_WEX_BATCH_MAX];
#endif
} Glm53WexStore;

static unsigned char *glm53_wex_alloc_aligned(size_t n, void **base_out) {
    size_t need = n + WEX4_PAGE;
    unsigned char *raw = (unsigned char *)malloc(need);
    if (!raw) { *base_out = NULL; return NULL; }
    uintptr_t p = (uintptr_t)raw;
    uintptr_t aligned = (p + (WEX4_PAGE - 1u)) & ~(uintptr_t)(WEX4_PAGE - 1u);
    *base_out = raw;
    return (unsigned char *)aligned;
}

static int glm53_wex_pread_drive(const Glm53WexStore *ws, int d, unsigned char *buf, size_t n, uint64_t off) {
#ifdef _WIN32
    if (ws->hdirect[d] != INVALID_HANDLE_VALUE) {
        size_t done = 0;
        while (done < n) {
            DWORD chunk = (n - done) > 0x40000000u ? 0x40000000u : (DWORD)(n - done);
            OVERLAPPED ov;
            memset(&ov, 0, sizeof(ov));
            uint64_t pos = off + done;
            ov.Offset = (DWORD)(pos & 0xFFFFFFFFu);
            ov.OffsetHigh = (DWORD)(pos >> 32);
            ov.hEvent = CreateEventA(NULL, TRUE, FALSE, NULL);
            if (!ov.hEvent) break;
            DWORD got = 0;
            BOOL ok = ReadFile(ws->hdirect[d], buf + done, chunk, &got, &ov);
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    ok = GetOverlappedResult(ws->hdirect[d], &ov, &got, TRUE);
                }
            }
            CloseHandle(ov.hEvent);
            if (!ok || got == 0) return -1;
            done += (size_t)got;
        }
        return done == n ? 0 : -1;
    }
#endif
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(ws->fds[d], buf + done, n - done, (off_t)(off + done));
        if (r <= 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static int glm53_wex_pick_drive(Glm53WexStore *ws) {
    if (ws->n_drives <= 1) return 0;
    unsigned int ticket = __atomic_fetch_add(&ws->rr_counter, 1u, __ATOMIC_RELAXED);
    int mod = (int)(ticket % (unsigned int)ws->weight_sum);
    int acc = 0;
    for (int d = 0; d < ws->n_drives; d++) {
        acc += ws->weights[d];
        if (mod < acc) return d;
    }
    return 0;
}

static int glm53_wex_file_size(const char *path, uint64_t *out_sz) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER li;
    BOOL ok = GetFileSizeEx(h, &li);
    CloseHandle(h);
    if (!ok || li.QuadPart < 0) return -1;
    *out_sz = (uint64_t)li.QuadPart;
    return 0;
#else
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    if (fseeko(f, 0, SEEK_END)) { fclose(f); return -1; }
    off_t sz = ftello(f);
    fclose(f);
    if (sz < 0) return -1;
    *out_sz = (uint64_t)sz;
    return 0;
#endif
}

static int glm53_wex_open_drive(Glm53WexStore *ws, int slot, const char *path,
                                const unsigned char *ref_page, uint64_t ref_size) {
    uint64_t sz = 0;
    if (glm53_wex_file_size(path, &sz) != 0) return -1;
    if (ref_size && sz != ref_size) return -1;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    if (ref_page) {
        unsigned char pg[WEX4_PAGE];
        if (pread(fd, pg, WEX4_PAGE, 0) != WEX4_PAGE || memcmp(pg, ref_page, WEX4_PAGE) != 0) {
            close(fd);
            return -1;
        }
    }
    ws->fds[slot] = fd;
#ifdef _WIN32
    ws->hdirect[slot] = INVALID_HANDLE_VALUE;
    const char *dir_env = getenv("COLI_DIRECT_OVERLAPPED");
    if (!dir_env || *dir_env != '0') {
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, NULL,
                               OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, NULL);
        if (h != INVALID_HANDLE_VALUE) ws->hdirect[slot] = h;
    }
#endif
    return 0;
}

static void glm53_wex_close(Glm53WexStore *ws) {
    if (!ws) return;
    for (int d = 0; d < ws->n_drives; d++) {
        if (ws->fds[d] >= 0) close(ws->fds[d]);
#ifdef _WIN32
        if (ws->hdirect[d] != INVALID_HANDLE_VALUE) CloseHandle(ws->hdirect[d]);
#endif
    }
    for (int i = 0; i < GLM53_WEX_BATCH_MAX; i++) {
        free(ws->pool_base[i]);
#ifdef _WIN32
        if (ws->pool_ev[i]) CloseHandle(ws->pool_ev[i]);
#endif
    }
    free(ws->map);
    memset(ws, 0, sizeof(*ws));
}

static int glm53_wex_try_open(Glm53WexStore *ws, const char *prefix,
                              int n_layers, int first_dense, int n_experts,
                              int hidden, int moe_inter, size_t e_slot) {
    memset(ws, 0, sizeof(*ws));
    for (int d = 0; d < GLM53_WEX_MAX_DRIVES; d++) {
        ws->fds[d] = -1;
#ifdef _WIN32
        ws->hdirect[d] = INVALID_HANDLE_VALUE;
#endif
    }
    const char *path = getenv("COLI_WEX_PATH");
    if (!path || !*path) return 0;

    uint64_t fsize = 0;
    if (glm53_wex_file_size(path, &fsize) != 0) { fprintf(stderr, "[glm53] WEX4 %s: cannot open/stat\n", path); exit(1); }
    if (fsize < WEX4_PAGE) { fprintf(stderr, "[glm53] WEX4 %s: shorter than 4096 B\n", path); exit(1); }

    if (glm53_wex_open_drive(ws, 0, path, NULL, 0) != 0) {
        fprintf(stderr, "[glm53] WEX4 %s: open failed\n", path);
        exit(1);
    }
    ws->n_drives = 1;
    ws->weights[0] = 100;
    ws->weight_sum = 100;
    ws->file_bytes = fsize;

    void *pg_base = NULL, *idx_base = NULL;
    unsigned char *page = glm53_wex_alloc_aligned(WEX4_PAGE, &pg_base);
    Wex4Header h;
    int hrc = (!page || glm53_wex_pread_drive(ws, 0, page, WEX4_PAGE, 0) != 0) ? -99 : wex4_parse_header(page, fsize, &h);
    if (hrc != 0) {
        fprintf(stderr, "[glm53] WEX4 %s: invalid header page (rc=%d, fsize=%llu)\n",
                path, hrc, (unsigned long long)fsize);
        free(pg_base); glm53_wex_close(ws); exit(1);
    }
    size_t idx_aligned = (size_t)wex4_align(h.index_bytes);
    unsigned char *index = glm53_wex_alloc_aligned(idx_aligned, &idx_base);
    Wex4Container c;
    const char *pin = getenv("COLI_WEX_ROOT");
    int orc = (!index || glm53_wex_pread_drive(ws, 0, index, idx_aligned, h.index_offset) != 0)
                  ? -99 : wex4_ts_open(page, index, fsize, pin, &c);
    if (orc != 0) {
        fprintf(stderr, "[glm53] WEX4 %s: container refused (rc=%d: bad root, index or layout)\n", path, orc);
        free(pg_base); free(idx_base); glm53_wex_close(ws); exit(1);
    }

    /* Register WNM4-I4 model blob if present */
    ws->pairs = 1u;
    if (c.v.meta && c.v.h.meta_bytes) {
        /* Respect pairs=0 if container explicitly states "pairs":0 */
        const char *mstr = (const char *)c.v.meta;
        for (size_t k = 0; k + 9 <= c.v.h.meta_bytes; k++) {
            if (memcmp(mstr + k, "\"pairs\":0", 9) == 0) { ws->pairs = 0u; break; }
        }
    }
    for (uint32_t b = 0; b < h.blobs; b++) {
        Wex4Blob bl;
        wex4_get_blob(&c.v, b, &bl);
        if (bl.kind == WEX4_BLOB_WNM4) {
            void *bb = NULL;
            size_t ba = (size_t)wex4_align(bl.bytes);
            unsigned char *bdata = glm53_wex_alloc_aligned(ba, &bb);
            unsigned char dig[32];
            if (!bdata || glm53_wex_pread_drive(ws, 0, bdata, ba, bl.offset) != 0) {
                fprintf(stderr, "[glm53] WEX4 %s: failed reading WNM4 blob\n", path);
                free(bb); free(pg_base); free(idx_base); glm53_wex_close(ws); exit(1);
            }
            wex4_sha256(bdata, bl.bytes, dig);
            if (memcmp(dig, bl.sha, 32u) != 0) {
                fprintf(stderr, "[glm53] WEX4 %s: WNM4 blob SHA-256 mismatch\n", path);
                free(bb); free(pg_base); free(idx_base); glm53_wex_close(ws); exit(1);
            }
            uint32_t mid = 0;
            if (coli_wex_register_wnr4_i4_model(bdata, (size_t)bl.bytes, &mid) != 0) {
                fprintf(stderr, "[glm53] WEX4 %s: failed registering WNM4-I4 model\n", path);
                free(bb); free(pg_base); free(idx_base); glm53_wex_close(ws); exit(1);
            }
            ws->model_id = mid;
            free(bb);
            break;
        }
    }

    ws->rows[0] = (uint32_t)moe_inter; ws->cols[0] = (uint32_t)hidden;
    ws->rows[1] = (uint32_t)moe_inter; ws->cols[1] = (uint32_t)hidden;
    ws->rows[2] = (uint32_t)hidden;    ws->cols[2] = (uint32_t)moe_inter;
    ws->raw_bytes = e_slot;
    ws->n_layers = n_layers;
    ws->first_dense = first_dense;
    ws->n_experts = n_experts;
    ws->map = (Glm53WexRec *)calloc((size_t)n_layers * (size_t)n_experts, sizeof(Glm53WexRec));
    if (!ws->map) { fprintf(stderr, "[glm53] WEX4: OOM map\n"); exit(1); }

    const char *ver = getenv("COLI_WEX_VERIFY");
    ws->verify = (ver && *ver && *ver != '0') ? 1 : 0;

    for (int i = first_dense; i < n_layers; i++) {
        for (int e = 0; e < n_experts; e++) {
            char name[512];
            snprintf(name, sizeof(name), "%slayers.%d.mlp.experts.%d.gate_proj.weight", prefix, i, e);
            int64_t ti = wex4_find(&c.v, (const unsigned char *)name, strlen(name));
            if (ti < 0) {
                fprintf(stderr, "[glm53] WEX4 %s: missing expert tensor '%s'\n", path, name);
                free(pg_base); free(idx_base); glm53_wex_close(ws); exit(1);
            }
            Wex4Tensor wt;
            Wex4Record rr;
            wex4_get_tensor(&c.v, (uint32_t)ti, &wt);
            wex4_get_record(&c.v, wt.record, &rr);
            if (rr.decoded != e_slot || (rr.codec != WEX4_CODEC_WNR4 && rr.codec != WEX4_CODEC_RAW)) {
                fprintf(stderr, "[glm53] WEX4 %s: unsupported record codec %u / size %u for '%s'\n",
                        path, rr.codec, rr.decoded, name);
                free(pg_base); free(idx_base); glm53_wex_close(ws); exit(1);
            }
            Glm53WexRec *dst = &ws->map[(size_t)i * (size_t)n_experts + (size_t)e];
            dst->offset = rr.offset;
            dst->stored = rr.stored;
            dst->decoded = rr.decoded;
            dst->owner = rr.owner;
            dst->codec = (uint8_t)rr.codec;
            memcpy(dst->sha, rr.sha, 32u);
            if (rr.codec == WEX4_CODEC_WNR4) ws->wnr4_recs++; else ws->raw_recs++;
        }
    }

    /* Optional multi-drive mirrors (COLI_WEX_EXTRA_MIRRORS + COLI_WEX_WEIGHTS) */
    const char *mirs = getenv("COLI_WEX_EXTRA_MIRRORS");
    if (mirs && *mirs) {
        const char *slash = strrchr(path, '/');
        const char *bslash = strrchr(path, '\\');
        const char *base = slash > bslash ? slash + 1 : (bslash ? bslash + 1 : path);
        char copy[2048];
        snprintf(copy, sizeof(copy), "%s", mirs);
        char *p = copy;
        while (*p && ws->n_drives < GLM53_WEX_MAX_DRIVES) {
            while (*p == ' ' || *p == ',' || *p == ';') p++;
            if (!*p) break;
            char *end = p;
            while (*end && *end != ',' && *end != ';') end++;
            char saved = *end; *end = 0;
            char mp[4096];
            snprintf(mp, sizeof(mp), "%s/%s", p, base);
            if (glm53_wex_open_drive(ws, ws->n_drives, mp, page, fsize) == 0) {
                ws->weights[ws->n_drives] = 100;
                ws->n_drives++;
                fprintf(stderr, "[glm53] WEX4 mirror active: %s\n", mp);
            }
            *end = saved;
            p = saved ? end + 1 : end;
        }
        const char *wenv = getenv("COLI_WEX_WEIGHTS");
        if (wenv && *wenv && ws->n_drives > 1) {
            int sum = 0, idx = 0;
            const char *wp = wenv;
            while (*wp && idx < ws->n_drives) {
                int v = atoi(wp);
                if (v < 1) v = 1;
                ws->weights[idx++] = v;
                sum += v;
                while (*wp && *wp != ',' && *wp != ';') wp++;
                if (*wp) wp++;
            }
            while (idx < ws->n_drives) { ws->weights[idx++] = 50; sum += 50; }
            ws->weight_sum = sum > 0 ? sum : ws->n_drives * 100;
        } else {
            ws->weight_sum = ws->n_drives * 100;
        }
    }

    free(pg_base);
    free(idx_base);
    ws->gpu_ok = coli_wex_cuda_nr4_i4_available();
    ws->on = 1;
    fprintf(stderr, "[glm53] WEX4 experts %s: %llu WNR4-I4 + %llu RAW records (%.2f GiB, pairs=%u, direct=%s, GPU decode=%s, %d drive(s))\n",
            path, (unsigned long long)ws->wnr4_recs, (unsigned long long)ws->raw_recs,
            (double)fsize / 1073741824.0, ws->pairs,
#ifdef _WIN32
            ws->hdirect[0] != INVALID_HANDLE_VALUE ? "on" : "off",
#else
            "pread",
#endif
            ws->gpu_ok ? "CUDA" : "CPU", ws->n_drives);
    return 1;
}

static void glm53_wex_read_batch(Glm53WexStore *ws, int n, const int *layers, const int *eids,
                                 unsigned char *const *dsts) {
    if (n <= 0) return;
    /* Try claiming the persistent aligned scratch pool (lock-free; concurrent worker threads fall back to malloc) */
    int use_pool = (__atomic_exchange_n(&ws->pool_busy, 1, __ATOMIC_ACQUIRE) == 0);
    int off0 = 0;
    while (off0 < n) {
        int b = n - off0;
        if (b > GLM53_WEX_BATCH_MAX) b = GLM53_WEX_BATCH_MAX;

        void *bases[GLM53_WEX_BATCH_MAX];
        unsigned char *bufs[GLM53_WEX_BATCH_MAX];
        const Glm53WexRec *recs[GLM53_WEX_BATCH_MAX];
        int io_err[GLM53_WEX_BATCH_MAX];

        for (int i = 0; i < b; i++) {
            const Glm53WexRec *rec = &ws->map[(size_t)layers[off0 + i] * (size_t)ws->n_experts + (size_t)eids[off0 + i]];
            recs[i] = rec;
            if (use_pool) {
                if (ws->pool_cap[i] < rec->stored) {
                    free(ws->pool_base[i]);
                    ws->pool_base[i] = NULL;
                    ws->pool_buf[i] = glm53_wex_alloc_aligned(rec->stored, &ws->pool_base[i]);
                    ws->pool_cap[i] = ws->pool_buf[i] ? rec->stored : 0;
                }
                bases[i] = NULL;
                bufs[i] = ws->pool_buf[i];
            } else {
                bufs[i] = glm53_wex_alloc_aligned(rec->stored, &bases[i]);
            }
            io_err[i] = bufs[i] ? 0 : -1;
        }

#ifdef _WIN32
        /* True async overlapped NVMe submission across all b experts simultaneously (zero CreateEvent/OMP overhead) */
        int all_direct = use_pool;
        int drvs[GLM53_WEX_BATCH_MAX];
        for (int i = 0; i < b; i++) {
            drvs[i] = glm53_wex_pick_drive(ws);
            if (ws->hdirect[drvs[i]] == INVALID_HANDLE_VALUE || recs[i]->stored > 0x40000000u) all_direct = 0;
        }
        if (all_direct) {
            OVERLAPPED ovs[GLM53_WEX_BATCH_MAX];
            HANDLE evs[GLM53_WEX_BATCH_MAX];
            int pending[GLM53_WEX_BATCH_MAX];
            int npend = 0;
            for (int i = 0; i < b; i++) {
                if (io_err[i]) continue;
                if (!ws->pool_ev[i]) ws->pool_ev[i] = CreateEventA(NULL, TRUE, FALSE, NULL);
                if (!ws->pool_ev[i]) { io_err[i] = -2; continue; }
                ResetEvent(ws->pool_ev[i]);
                memset(&ovs[i], 0, sizeof(ovs[i]));
                ovs[i].Offset = (DWORD)(recs[i]->offset & 0xFFFFFFFFu);
                ovs[i].OffsetHigh = (DWORD)(recs[i]->offset >> 32);
                ovs[i].hEvent = ws->pool_ev[i];
                DWORD got = 0;
                BOOL ok = ReadFile(ws->hdirect[drvs[i]], bufs[i], (DWORD)recs[i]->stored, &got, &ovs[i]);
                if (!ok) {
                    if (GetLastError() == ERROR_IO_PENDING) {
                        evs[npend] = ws->pool_ev[i];
                        pending[npend++] = i;
                    } else {
                        io_err[i] = -2;
                    }
                } else if (got != (DWORD)recs[i]->stored) {
                    io_err[i] = -2;
                }
            }
            if (npend > 0) {
                WaitForMultipleObjects((DWORD)npend, evs, TRUE, INFINITE);
                for (int k = 0; k < npend; k++) {
                    int i = pending[k];
                    DWORD got = 0;
                    if (!GetOverlappedResult(ws->hdirect[drvs[i]], &ovs[i], &got, FALSE) || got != (DWORD)recs[i]->stored)
                        io_err[i] = -2;
                }
            }
            if (ws->verify) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(b > 1)
#endif
                for (int i = 0; i < b; i++) {
                    if (io_err[i]) continue;
                    unsigned char dig[32];
                    wex4_sha256(bufs[i], recs[i]->stored, dig);
                    if (memcmp(dig, recs[i]->sha, 32u) != 0) io_err[i] = -3;
                }
            }
        } else
#endif
        {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(b > 1)
#endif
            for (int i = 0; i < b; i++) {
                if (io_err[i]) continue;
                int drv = glm53_wex_pick_drive(ws);
                if (glm53_wex_pread_drive(ws, drv, bufs[i], recs[i]->stored, recs[i]->offset) != 0) {
                    io_err[i] = -2;
                    continue;
                }
                if (ws->verify) {
                    unsigned char dig[32];
                    wex4_sha256(bufs[i], recs[i]->stored, dig);
                    if (memcmp(dig, recs[i]->sha, 32u) != 0) io_err[i] = -3;
                }
            }
        }

        const unsigned char *gpu_recs[GLM53_WEX_BATCH_MAX];
        size_t gpu_tots[GLM53_WEX_BATCH_MAX];
        uint32_t gpu_owns[GLM53_WEX_BATCH_MAX];
        unsigned char *gpu_dsts[GLM53_WEX_BATCH_MAX];
        int gpu_map[GLM53_WEX_BATCH_MAX];
        int gpu_st[GLM53_WEX_BATCH_MAX];
        int ngpu = 0;

        for (int i = 0; i < b; i++) {
            if (io_err[i]) {
                fprintf(stderr, "[glm53] WEX4 I/O or SHA error (%d) on L%d E%d\n",
                        io_err[i], layers[off0 + i], eids[off0 + i]);
                exit(1);
            }
            if (recs[i]->codec == WEX4_CODEC_RAW) {
                memcpy(dsts[off0 + i], bufs[i], recs[i]->decoded);
            } else if (ws->gpu_ok) {
                gpu_recs[ngpu] = bufs[i];
                gpu_tots[ngpu] = recs[i]->stored;
                gpu_owns[ngpu] = recs[i]->owner;
                gpu_dsts[ngpu] = dsts[off0 + i];
                gpu_map[ngpu] = i;
                gpu_st[ngpu] = 1;
                ngpu++;
            }
        }

        if (ngpu > 0) {
            coli_wex_decode_wnr4_i4_batch_to_host(
                ngpu, 3u, ws->rows, ws->cols, ws->pairs,
                gpu_recs, gpu_tots, gpu_owns, 0, gpu_dsts, gpu_st);
        }

        /* CPU fallback for any record not decoded on GPU */
        int cpu_list[GLM53_WEX_BATCH_MAX], ncpu = 0;
        if (ws->gpu_ok) {
            for (int j = 0; j < ngpu; j++) {
                if (gpu_st[j] != 0) cpu_list[ncpu++] = gpu_map[j];
            }
        } else {
            for (int i = 0; i < b; i++) {
                if (recs[i]->codec == WEX4_CODEC_WNR4) cpu_list[ncpu++] = i;
            }
        }
        if (ncpu > 0) {
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) if(ncpu > 1)
#endif
            for (int k = 0; k < ncpu; k++) {
                int i = cpu_list[k];
                int rc = coli_wex_decode_wnr4_i4_record(
                    3u, ws->rows, ws->cols, ws->pairs,
                    bufs[i], recs[i]->stored, recs[i]->owner,
                    dsts[off0 + i], recs[i]->decoded);
                if (rc != 0) {
                    fprintf(stderr, "[glm53] WEX4 WNR4-I4 decode failed (%d) on L%d E%d\n",
                            rc, layers[off0 + i], eids[off0 + i]);
                    exit(1);
                }
            }
        }

        if (!use_pool) {
            for (int i = 0; i < b; i++) free(bases[i]);
        }
        off0 += b;
    }
    if (use_pool) __atomic_store_n(&ws->pool_busy, 0, __ATOMIC_RELEASE);
}

static void glm53_wex_read_one(Glm53WexStore *ws, int layer, int eid, unsigned char *dst) {
    glm53_wex_read_batch(ws, 1, &layer, &eid, &dst);
}

#endif /* GLM53_WEX_H */
