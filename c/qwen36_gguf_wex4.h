/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* qwen36_gguf_wex4.h -- a GGUF's routed experts from a WEX4 container (Q36_WEX4=<file>).
 *
 * The container is written by Wex-WRN2 wex4/gguf2wex4.py from the same GGUF: every routed
 * expert is ONE 4 KiB-aligned RAW record holding its gate | up | down rows as the GGUF has
 * them (tensors NAME#E), and a layer's experts are consecutive records of one stored size.
 * That is exactly the colibri container's packed layout (tools/gguf_import.py --mode copy),
 * so the loader's packed read serves it: one aligned read per expert, the same bytes the
 * three reads from the GGUF give. Dense tensors keep coming from the GGUF.
 *
 * Off unless Q36_WEX4 names a file. The container must be of this GGUF: the header page and
 * the index pass wex4_parse_header / wex4_open (every rule of the spec), each GGUF part's
 * header bytes equal the blob (kind 32) the container keeps of it, each layer's records
 * have the names, sizes, codec and placement checked below, and each layer's first and last
 * expert records pass their SHA-256 and equal the GGUF's bytes (two GGUFs of one model and
 * one recipe share their header, so the header alone does not tell them apart); anything
 * else stops the load. The other records are not hashed at load (wex4_verify does that).
 * COLI_WEX_ROOT=<64 hex> pins the container's root. Included by qwen36.c after
 * gguf_map_experts, whose per-layer types and sizes (eb_g, eb_u, eb_d) it checks against. */
#ifndef QWEN36_GGUF_WEX4_H
#define QWEN36_GGUF_WEX4_H

#define Q36W_BLOB_GGUF_HEADER 32u

static int q36w_read(int fd, void *buf, int64_t n, int64_t off) {
    unsigned char *p = (unsigned char *)buf;
    while (n > 0) {
        ssize_t r = pread(fd, p, (size_t)(n > (1 << 30) ? (1 << 30) : n), (off_t)off);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; return -1; }
        p += r; off += r; n -= r;
    }
    return 0;
}

static void q36w_fail(const char *path, const char *why) {
    fprintf(stderr, "Q36_WEX4 %s: %s\n", path, why); exit(1);
}

static void q36_gguf_wex4(Model *m, const char *path) {
    Cfg *c = &m->c;
#ifdef _WIN32
    int fd = open(path, O_RDONLY | O_BINARY);
#else
    int fd = open(path, O_RDONLY);
#endif
    if (fd < 0) q36w_fail(path, strerror(errno));
    struct stat st;
    if (fstat(fd, &st)) q36w_fail(path, "stat failed");
    unsigned char page[WEX4_PAGE];
    Wex4Header h;
    if (q36w_read(fd, page, WEX4_PAGE, 0) || wex4_parse_header(page, (uint64_t)st.st_size, &h))
        q36w_fail(path, "not a valid WEX4 container (header page)");
    char root[65];
    for (int i = 0; i < 32; i++) snprintf(root + 2 * i, 3, "%02x", h.root[i]);
    const char *pin = getenv("COLI_WEX_ROOT");
    if (pin && *pin && strcmp(pin, root)) q36w_fail(path, "root differs from COLI_WEX_ROOT");
    size_t ilen = (size_t)wex4_align(h.index_bytes);
    unsigned char *index = (unsigned char *)malloc(ilen ? ilen : 1);
    Wex4View v;
    if (!index || q36w_read(fd, index, (int64_t)ilen, (int64_t)h.index_offset) || wex4_open(&h, index, ilen, &v))
        q36w_fail(path, "index refused");

    /* the container is of this GGUF: each part's header bytes, verbatim */
    int parts = 0;
    unsigned char *seen = (unsigned char *)calloc((size_t)g_gg.n_files, 1);   /* an id twice would leave a part unchecked */
    if (!seen) q36w_fail(path, "out of memory");
    for (uint32_t b = 0; b < h.blobs; b++) {
        Wex4Blob bl; wex4_get_blob(&v, b, &bl);
        if (bl.kind != Q36W_BLOB_GGUF_HEADER) continue;
        if (bl.id >= (uint32_t)g_gg.n_files || seen[bl.id]++) q36w_fail(path, "holds more GGUF parts than the model has");
        unsigned char *a = (unsigned char *)malloc((size_t)bl.bytes), *g = (unsigned char *)malloc((size_t)bl.bytes), dg[32];
        if (!a || !g) q36w_fail(path, "out of memory");
        if (q36w_read(fd, a, (int64_t)bl.bytes, (int64_t)bl.offset)) q36w_fail(path, "blob read failed");
        wex4_sha256(a, (size_t)bl.bytes, dg);
        if (memcmp(dg, bl.sha, 32)) q36w_fail(path, "GGUF header blob fails its SHA-256");
        if (q36w_read(g_gg.fds[bl.id], g, (int64_t)bl.bytes, 0) || memcmp(a, g, (size_t)bl.bytes))
            q36w_fail(path, "was not made from this GGUF (a part's header differs)");
        free(a); free(g); parts++;
    }
    free(seen);
    if (parts != g_gg.n_files) q36w_fail(path, "does not name every part of this GGUF");

    gguf_tensor *lt = (gguf_tensor *)calloc((size_t)c->n_layers, sizeof(gguf_tensor));
    if (!lt) q36w_fail(path, "out of memory");
    const int file = g_gg.n_files;
    double mb = 0;
    for (int i = 0; i < c->n_layers; i++) {
        if (q36_dense_l(c, i)) continue;
        GqExp *x = &m->gqx[i];
        if (x->packed) q36w_fail(path, "the model is a colibri container already (its experts are packed)");
        const int64_t eb[3] = { x->eb_g, x->eb_u, x->eb_d };
        const char *kind[3] = { "gate", "up", "down" };
        Wex4Record r0 = {0}; uint32_t first = 0;
        for (int e = 0; e < c->n_experts; e++) {
            char nm[3][112]; int64_t at = 0;
            for (int k = 0; k < 3; k++) snprintf(nm[k], sizeof nm[k], "blk.%d.ffn_%s_exps.weight#%d", i, kind[k], e);
            int64_t ti = wex4_find(&v, (const unsigned char *)nm[0], strlen(nm[0]));
            Wex4Tensor t; Wex4Record r;
            if (ti < 0) q36w_fail(path, "an expert of the model is missing");
            wex4_get_tensor(&v, (uint32_t)ti, &t);
            if (!e) { first = t.record; wex4_get_record(&v, first, &r0); }
            if (t.record != first + (uint32_t)e || t.record >= h.records) q36w_fail(path, "a layer's experts are not consecutive records");
            wex4_get_record(&v, t.record, &r);
            if (r.codec != WEX4_CODEC_RAW || r.flags || r.tensor_count != 3 || r.first_tensor != (uint32_t)ti ||
                r.stored != r0.stored || r.offset != r0.offset + (uint64_t)e * r0.stored ||
                (int64_t)r.decoded != eb[0] + eb[1] + eb[2])
                q36w_fail(path, "an expert record is not the GGUF's gate|up|down slot");
            for (int k = 0; k < 3; k++) {
                wex4_get_tensor(&v, r.first_tensor + (uint32_t)k, &t);
                if (t.name_len != strlen(nm[k]) || memcmp(t.name, nm[k], t.name_len) || t.record_count != 1 ||
                    (int64_t)t.offset != at || (int64_t)t.nbytes != eb[k])
                    q36w_fail(path, "an expert record's tensors are not the GGUF's slices");
                at += eb[k];
            }
        }
        /* experts 0 and n-1 against the GGUF: same file, not only the same header */
        const int64_t slot = eb[0] + eb[1] + eb[2];
        unsigned char *a = (unsigned char *)malloc((size_t)r0.stored), *g = (unsigned char *)malloc((size_t)slot), dg[32];
        if (!a || !g) q36w_fail(path, "out of memory");
        for (int e = 0; e < c->n_experts; e += c->n_experts > 1 ? c->n_experts - 1 : 1) {
            Wex4Record r; wex4_get_record(&v, first + (uint32_t)e, &r);
            if (q36w_read(fd, a, r.stored, (int64_t)r.offset)) q36w_fail(path, "record read failed");
            wex4_sha256(a, r.stored, dg);
            if (memcmp(dg, r.sha, 32)) q36w_fail(path, "an expert record fails its SHA-256");
            if (gguf_read(&g_gg, x->g, g, (int64_t)e * eb[0], eb[0]) || gguf_read(&g_gg, x->u, g + eb[0], (int64_t)e * eb[1], eb[1]) ||
                gguf_read(&g_gg, x->d, g + eb[0] + eb[1], (int64_t)e * eb[2], eb[2]))
                q36w_fail(path, "GGUF read failed");
            if (memcmp(a, g, (size_t)slot)) q36w_fail(path, "was not made from this GGUF (an expert's bytes differ)");
        }
        free(a); free(g);
        gguf_tensor *p = &lt[i];
        p->name = "experts (WEX4)"; p->type = x->tg; p->n_dims = 2;
        p->ne[0] = r0.stored; p->ne[1] = c->n_experts; p->ne[2] = p->ne[3] = 1;
        p->file = file; p->off = r0.offset; p->nbytes = (int64_t)r0.stored * c->n_experts; p->used = 1;
        x->packed = p; x->stride = r0.stored;
        mb = r0.stored / 1048576.0;
    }
    /* the container becomes one more part: gguf_read reads it, gguf_close closes it */
    int *fds = (int *)realloc(g_gg.fds, sizeof(int) * (size_t)(file + 1));
    if (fds) g_gg.fds = fds;
    char **paths = (char **)realloc(g_gg.paths, sizeof(char *) * (size_t)(file + 1));
    if (paths) g_gg.paths = paths;
    if (!fds || !paths) q36w_fail(path, "out of memory");
    g_gg.fds[file] = fd; g_gg.paths[file] = strdup(path);
#ifdef _WIN32
    /* CRITICAL: grow g_gg.wh so gguf_read never reads past the array on Windows, and open an
     * overlapped handle so OpenMP warmstart/streaming threads read concurrently at full NVMe QD. */
    if (g_gg.wh) {
        HANDLE *wh = (HANDLE *)realloc(g_gg.wh, sizeof(HANDLE) * (size_t)(file + 1));
        if (!wh) q36w_fail(path, "out of memory");
        g_gg.wh = wh;
        HANDLE h = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
#ifdef FILE_SKIP_SET_EVENT_ON_HANDLE
        if (h != INVALID_HANDLE_VALUE) SetFileCompletionNotificationModes(h, FILE_SKIP_SET_EVENT_ON_HANDLE);
#endif
        g_gg.wh[file] = (h == INVALID_HANDLE_VALUE) ? NULL : h;
    }
    g_gg.wex_wh[0] = g_gg.wh ? g_gg.wh[file] : NULL;
    {
        HANDLE nbh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                                 OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, NULL);
#ifdef FILE_SKIP_SET_EVENT_ON_HANDLE
        if (nbh != INVALID_HANDLE_VALUE) SetFileCompletionNotificationModes(nbh, FILE_SKIP_SET_EVENT_ON_HANDLE);
#endif
        g_gg.wex_nb_wh[0] = (nbh == INVALID_HANDLE_VALUE) ? NULL : nbh;
    }
#endif
    g_gg.n_files = file + 1;
    g_gg.wex_file = file;
    g_gg.wex_fds[0] = fd;
    g_gg.wex_nmirrors = 1;
    /* Optional multi-drive NVMe mirror striping (COLI_WEX_EXTRA_MIRRORS + COLI_WEX_WEIGHTS):
     * verifies exact file size and 4096-byte header page (which holds the SHA-256 root) before striping. */
    {
        const char *mlist = getenv("COLI_WEX_EXTRA_MIRRORS");
        if (mlist && *mlist) {
            const char *base = path + strlen(path);
            while (base > path && base[-1] != '/' && base[-1] != '\\') base--;
            char dirs[4096];
            snprintf(dirs, sizeof dirs, "%s", mlist);
            for (char *dir = dirs, *next; dir && *dir && g_gg.wex_nmirrors < 4; dir = next) {
                char *sep = dir; while (*sep && *sep != ';' && *sep != ',') sep++;
                next = *sep ? sep + 1 : NULL; *sep = 0;
                while (*dir == ' ') dir++;
                if (!*dir) continue;
                char mirror[8192];
                snprintf(mirror, sizeof mirror, "%s/%s", dir, base);
#ifdef _WIN32
                int mfd = open(mirror, O_RDONLY | O_BINARY);
#else
                int mfd = open(mirror, O_RDONLY);
#endif
                if (mfd < 0) continue;
                struct stat mst;
                unsigned char mpage[WEX4_PAGE];
                if (fstat(mfd, &mst) || mst.st_size != st.st_size || q36w_read(mfd, mpage, WEX4_PAGE, 0) ||
                    memcmp(mpage, page, WEX4_PAGE)) {
                    close(mfd);
                    continue;
                }
                int mi = g_gg.wex_nmirrors++;
                g_gg.wex_fds[mi] = mfd;
#ifdef _WIN32
                HANDLE mh = CreateFileA(mirror, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, NULL);
#ifdef FILE_SKIP_SET_EVENT_ON_HANDLE
                if (mh != INVALID_HANDLE_VALUE) SetFileCompletionNotificationModes(mh, FILE_SKIP_SET_EVENT_ON_HANDLE);
#endif
                g_gg.wex_wh[mi] = (mh == INVALID_HANDLE_VALUE) ? NULL : mh;
                HANDLE mnb = CreateFileA(mirror, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, NULL,
                                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING, NULL);
#ifdef FILE_SKIP_SET_EVENT_ON_HANDLE
                if (mnb != INVALID_HANDLE_VALUE) SetFileCompletionNotificationModes(mnb, FILE_SKIP_SET_EVENT_ON_HANDLE);
#endif
                g_gg.wex_nb_wh[mi] = (mnb == INVALID_HANDLE_VALUE) ? NULL : mnb;
#endif
                fprintf(stderr, "[gguf] WEX4 mirror active: %s\n", mirror);
            }
        }
        double w[4] = {1, 1, 1, 1}, sum = 0;
        int custom = 0;
        const char *wt = getenv("COLI_WEX_WEIGHTS");
        if (wt && *wt && g_gg.wex_nmirrors > 1) {
            char b[128]; snprintf(b, sizeof b, "%s", wt);
            int k = 0, bad = 0;
            for (char *tok = strtok(b, ", "); tok; tok = strtok(NULL, ", ")) {
                double v = atof(tok);
                if (!(v > 0) || k >= 4) { bad = 1; break; }
                w[k++] = v;
            }
            custom = !bad && k == g_gg.wex_nmirrors;
        }
        if (!custom) for (int r = 0; r < 4; r++) w[r] = 1;
        for (int r = 0; r < g_gg.wex_nmirrors; r++) sum += w[r];
        double acc = 0;
        for (int r = 0; r < g_gg.wex_nmirrors; r++) { acc += w[r]; g_gg.wex_cut[r] = (int)(acc / sum * 256.0 + 0.5); }
        g_gg.wex_cut[g_gg.wex_nmirrors - 1] = 256;
    }
    free(index);
    fprintf(stderr, "[gguf] experts from WEX4 %s (root %s): one read each, %.2f MB a slot, %d drive(s)\n",
            path, root, mb, g_gg.wex_nmirrors);
}

#endif /* QWEN36_GGUF_WEX4_H */
