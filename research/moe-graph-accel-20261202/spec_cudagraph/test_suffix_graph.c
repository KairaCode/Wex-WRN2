/* SPDX-License-Identifier: Apache-2.0
 * Unit tests and realistic benchmarks for #4a WEX Suffix/Token-Transition Graph Drafter.
 *
 * Build (MSYS2 UCRT64):
 *   gcc -O3 -std=c99 -Wall -Wextra -Werror test_suffix_graph.c -o test_suffix_graph.exe
 * Run from repo root:
 *   ./research/moe-graph-accel-20261202/spec_cudagraph/test_suffix_graph.exe */
#include "wex_suffix_graph.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_sec(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER cur;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cur);
    return (double)cur.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #cond); \
        exit(1); \
    } \
} while (0)

/* ---- Unit Tests --------------------------------------------------------- */

static void test_edge_cases(void) {
    WexSuffixGraph sg;
    unsigned char small_buf[128];
    uint32_t out[WEX_SG_MAX_DRAFT];
    float conf[WEX_SG_MAX_DRAFT];
    uint32_t ctx[4] = {10u, 20u, 30u, 40u};
    size_t ab = wex_sg_arena_bytes(10u);
    void *arena = malloc(ab);
    CHECK(arena != NULL);

    /* Invalid init arguments */
    CHECK(wex_sg_init(NULL, arena, ab) == -1);
    CHECK(wex_sg_init(&sg, NULL, ab) == -1);
    CHECK(wex_sg_init(&sg, small_buf, sizeof(small_buf)) == -1);
    CHECK(wex_sg_init(&sg, arena, ab) == 0);
    CHECK(sg.cap == 1024u);

    /* Zero-length / NULL / too-short context */
    wex_sg_ingest(&sg, NULL, 0u);
    wex_sg_ingest(&sg, ctx, 0u);
    CHECK(wex_sg_draft(&sg, NULL, 0u, 8u, out, conf) == 0u);
    CHECK(wex_sg_draft(&sg, ctx, 0u, 8u, out, conf) == 0u);
    CHECK(wex_sg_draft(&sg, ctx, 1u, 8u, out, conf) == 0u);
    CHECK(wex_sg_draft(&sg, ctx, 4u, 0u, out, conf) == 0u);
    CHECK(wex_sg_draft(&sg, ctx, 4u, 8u, NULL, conf) == 0u);

    /* NULL out_conf and max_k > WEX_SG_MAX_DRAFT clamping */
    wex_sg_ingest(&sg, ctx, 4u);
    CHECK(wex_sg_draft(&sg, ctx, 2u, 128u, out, NULL) == 2u);
    CHECK(out[0] == 30u && out[1] == 40u);

    /* Reset clears learned edges */
    wex_sg_reset(&sg);
    CHECK(sg.step == 0u && sg.tail_len == 0u && sg.stats.tokens_ingested == 0u);
    CHECK(wex_sg_draft(&sg, ctx, 2u, 8u, out, conf) == 0u);

    free(arena);
}

static void test_exact_match_and_incremental(void) {
    WexSuffixGraph sg;
    size_t ab = wex_sg_arena_bytes(12u);
    void *arena = malloc(ab);
    uint32_t seq[16] = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116};
    uint32_t out[16];
    float conf[16];
    uint32_t n, i;

    CHECK(arena != NULL);
    CHECK(wex_sg_init(&sg, arena, ab) == 0);

    /* Bulk ingest */
    wex_sg_ingest(&sg, seq, 16u);
    n = wex_sg_draft(&sg, seq, 4u, 8u, out, conf);
    CHECK(n == 8u);
    for (i = 0u; i < 8u; i++) {
        CHECK(out[i] == seq[4u + i]);
        CHECK(conf[i] > 0.5f && conf[i] <= 1.0f);
    }

    /* Incremental 1-token ingest must produce identical graph transitions */
    wex_sg_reset(&sg);
    for (i = 0u; i < 16u; i++) {
        wex_sg_ingest(&sg, &seq[i], 1u);
    }
    n = wex_sg_draft(&sg, seq, 6u, 10u, out, conf);
    CHECK(n == 10u);
    for (i = 0u; i < 10u; i++) {
        CHECK(out[i] == seq[6u + i]);
    }

    /* Context break prevents spurious cross-document edge */
    wex_sg_break_context(&sg);
    {
        uint32_t doc2[3] = {900, 901, 902};
        uint32_t bridge_ctx[2] = {115, 116};
        wex_sg_ingest(&sg, doc2, 3u);
        CHECK(wex_sg_draft(&sg, bridge_ctx, 2u, 4u, out, conf) == 0u);
    }

    free(arena);
}

static void test_order_fallback(void) {
    WexSuffixGraph sg;
    size_t ab = wex_sg_arena_bytes(12u);
    void *arena = malloc(ab);
    uint32_t out[8];
    float conf[8];

    /* Order-8 suffix: [1,2,3,4,5,6,7,8] -> 800
     * Order-4 suffix: [5,6,7,8] -> 400 (from different prefix [91,92,93,94,5,6,7,8])
     * Order-2 suffix: [7,8] -> 200 (from [50,51,7,8]) */
    uint32_t s8[9] = {1, 2, 3, 4, 5, 6, 7, 8, 800};
    uint32_t s4[9] = {91, 92, 93, 94, 5, 6, 7, 8, 400};
    uint32_t s2[5] = {50, 51, 7, 8, 200};

    uint32_t q8[8] = {1, 2, 3, 4, 5, 6, 7, 8};       /* matches order 8 -> 800 */
    uint32_t q4[8] = {70, 71, 72, 73, 5, 6, 7, 8};   /* order 8 miss, falls back to order 4 -> 400 */
    uint32_t q2[8] = {70, 71, 72, 73, 74, 75, 7, 8}; /* falls back to order 2 -> 200 */
    uint32_t q0[4] = {999, 998, 997, 996};           /* no match -> 0 */

    CHECK(arena != NULL);
    CHECK(wex_sg_init(&sg, arena, ab) == 0);

    wex_sg_ingest(&sg, s2, 5u);
    wex_sg_break_context(&sg);
    wex_sg_ingest(&sg, s4, 9u);
    wex_sg_break_context(&sg);
    wex_sg_ingest(&sg, s8, 9u);

    /* Re-ingest s2/s4 earlier or check longest-first priority:
     * Note: s8 also updates [5,6,7,8] and [7,8], so let's verify longest suffix specifically:
     * q8 has order-8 exact match -> 800!
     * Now ingest a fresh s4_only with unique 4-gram [15,16,7,8]->404 and s2_only [77,78]->202. */
    CHECK(wex_sg_draft(&sg, q8, 8u, 1u, out, conf) == 1u);
    CHECK(out[0] == 800u);

    wex_sg_reset(&sg);
    {
        uint32_t a8[9] = {1, 2, 3, 4, 5, 6, 7, 8, 800};
        uint32_t b4[6] = {99, 5, 6, 7, 8, 400};
        uint32_t c2[4] = {88, 7, 8, 200};
        /* Ingest longest first, then shorter variants with distinct prefixes so order 8 stays 800,
         * order 4 gets [5,6,7,8]->400 (more recent), order 2 gets [7,8]->200 (most recent). */
        wex_sg_ingest(&sg, a8, 9u);
        wex_sg_break_context(&sg);
        wex_sg_ingest(&sg, b4, 6u);
        wex_sg_break_context(&sg);
        wex_sg_ingest(&sg, c2, 4u);

        CHECK(wex_sg_draft(&sg, q8, 8u, 1u, out, conf) == 1u);
        CHECK(out[0] == 800u); /* order-8 overrides newer order-4 and order-2! */

        CHECK(wex_sg_draft(&sg, q4, 8u, 1u, out, conf) == 1u);
        CHECK(out[0] == 400u); /* order-4 overrides newer order-2! */

        CHECK(wex_sg_draft(&sg, q2, 8u, 1u, out, conf) == 1u);
        CHECK(out[0] == 200u); /* falls back to order-2! */

        CHECK(wex_sg_draft(&sg, q0, 4u, 4u, out, conf) == 0u);
    }

    free(arena);
}

static void test_recency_weighting(void) {
    WexSuffixGraph sg;
    size_t ab = wex_sg_arena_bytes(12u);
    void *arena = malloc(ab);
    uint32_t out[4];
    float conf[4];
    uint32_t p_old[3] = {10, 20, 100};
    uint32_t p_new[3] = {10, 20, 200};
    uint32_t ctx[2] = {10, 20};
    uint32_t filler[64];
    uint32_t i;

    CHECK(arena != NULL);
    CHECK(wex_sg_init(&sg, arena, ab) == 0);

    /* Observe 10,20 -> 100 twice early */
    wex_sg_ingest(&sg, p_old, 3u);
    wex_sg_break_context(&sg);
    wex_sg_ingest(&sg, p_old, 3u);
    wex_sg_break_context(&sg);
    CHECK(wex_sg_draft(&sg, ctx, 2u, 1u, out, conf) == 1u && out[0] == 100u);

    /* Advance recency clock by > 4096 tokens so old observation decays */
    for (i = 0u; i < 64u; i++) filler[i] = 50000u + i;
    for (i = 0u; i < 80u; i++) {
        wex_sg_break_context(&sg);
        wex_sg_ingest(&sg, filler, 64u);
    }

    /* Single recent observation of 10,20 -> 200 must now win over stale 100 */
    wex_sg_break_context(&sg);
    wex_sg_ingest(&sg, p_new, 3u);
    CHECK(wex_sg_draft(&sg, ctx, 2u, 1u, out, conf) == 1u && out[0] == 200u);

    free(arena);
}

static void test_collision_and_eviction_safety(void) {
    WexSuffixGraph sg;
    /* Tiny 64-slot arena (2048 bytes) intentionally flooded with > 100,000 n-grams */
    size_t ab = wex_sg_arena_bytes(6u);
    void *arena = malloc(ab);
    uint32_t stream[16384];
    uint32_t out[8];
    uint32_t i, n;

    CHECK(arena != NULL);
    CHECK(wex_sg_init(&sg, arena, ab) == 0);
    CHECK(sg.cap == 64u);

    for (i = 0u; i < 16384u; i++) stream[i] = 1000u + i;
    wex_sg_ingest(&sg, stream, 16384u);
    CHECK(sg.stats.evictions > 10000u);

    /* Most recently ingested tail must still be safely queryable (LRU kept it) */
    n = wex_sg_draft(&sg, stream + 16376u, 4u, 4u, out, NULL);
    CHECK(n >= 1u && out[0] == stream[16380u]);

    free(arena);
}

static void test_cycle_prevention(void) {
    WexSuffixGraph sg;
    size_t ab = wex_sg_arena_bytes(11u);
    void *arena = malloc(ab);
    uint32_t out[WEX_SG_MAX_DRAFT];
    float conf[WEX_SG_MAX_DRAFT];
    uint32_t n;

    CHECK(arena != NULL);
    CHECK(wex_sg_init(&sg, arena, ab) == 0);

    /* 1-cycle: [7, 7] -> 7 */
    {
        uint32_t c1[3] = {7u, 7u, 7u};
        uint32_t ctx1[2] = {7u, 7u};
        wex_sg_ingest(&sg, c1, 3u);
        n = wex_sg_draft(&sg, ctx1, 2u, 32u, out, conf);
        CHECK(n > 0u && n < 32u);
        CHECK(sg.stats.cycle_breaks >= 1u);
    }

    /* 2-cycle: [10, 20, 10, 20] */
    wex_sg_reset(&sg);
    {
        uint32_t c2[4] = {10u, 20u, 10u, 20u};
        uint32_t ctx2[2] = {10u, 20u};
        wex_sg_ingest(&sg, c2, 4u);
        n = wex_sg_draft(&sg, ctx2, 2u, 32u, out, conf);
        CHECK(n > 0u && n < 32u);
        CHECK(sg.stats.cycle_breaks >= 1u);
    }

    /* 3-cycle: [1, 2, 3, 1, 2, 3] */
    wex_sg_reset(&sg);
    {
        uint32_t c3[6] = {1u, 2u, 3u, 1u, 2u, 3u};
        uint32_t ctx3[2] = {1u, 2u};
        wex_sg_ingest(&sg, c3, 6u);
        n = wex_sg_draft(&sg, ctx3, 2u, 32u, out, conf);
        CHECK(n > 0u && n < 32u);
        CHECK(sg.stats.cycle_breaks >= 1u);
    }

    free(arena);
}

/* ---- Tokenizer & Realistic Corpus Benchmark ----------------------------- */

static uint32_t fnv1a_tok(const unsigned char *s, size_t len) {
    uint32_t h = UINT32_C(2166136261);
    size_t i;
    for (i = 0u; i < len; i++) {
        h ^= (uint32_t)s[i];
        h *= UINT32_C(16777619);
    }
    return h ? h : 1u;
}

/* Realistic subword/word-level tokenizer for C/Markdown/JSON (~3.5-4.5 chars/token):
 * groups identifiers (capped at 12 chars), numbers, horizontal spaces, newlines, and 1-2 char operators. */
typedef struct {
    uint32_t *data;
    size_t    len;
    size_t    bytes;
} TokSeq;

static int load_and_tokenize(const char *path, TokSeq *out) {
    FILE *f = fopen(path, "rb");
    long fsz;
    unsigned char *buf;
    size_t nread, i = 0u, cap = 4096u, len = 0u;
    uint32_t *toks;

    memset(out, 0, sizeof(*out));
    if (!f) return -1;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return -1; }
    fsz = ftell(f);
    if (fsz <= 0) { fclose(f); return -1; }
    rewind(f);

    buf = (unsigned char *)malloc((size_t)fsz);
    if (!buf) { fclose(f); return -1; }
    nread = fread(buf, 1u, (size_t)fsz, f);
    fclose(f);

    toks = (uint32_t *)malloc(cap * sizeof(uint32_t));
    if (!toks) { free(buf); return -1; }

    while (i < nread) {
        size_t start = i;
        unsigned char c = buf[i];
        if (isalpha(c) || c == '_') {
            i++;
            while (i < nread && (isalnum(buf[i]) || buf[i] == '_') && (i - start) < 12u) i++;
        } else if (isdigit(c)) {
            i++;
            while (i < nread && (isalnum(buf[i]) || buf[i] == '.') && (i - start) < 8u) i++;
        } else if (c == ' ' || c == '\t') {
            i++;
            while (i < nread && buf[i] == c && (i - start) < 8u) i++;
        } else if (c == '\r' && i + 1u < nread && buf[i + 1u] == '\n') {
            i += 2u;
        } else {
            i++;
            if (i < nread && (
                (c == '-' && buf[i] == '>') || (c == '=' && buf[i] == '=') ||
                (c == '!' && buf[i] == '=') || (c == '<' && (buf[i] == '=' || buf[i] == '<')) ||
                (c == '>' && (buf[i] == '=' || buf[i] == '>')) || (c == '&' && buf[i] == '&') ||
                (c == '|' && buf[i] == '|') || (c == '/' && (buf[i] == '/' || buf[i] == '*')) ||
                (c == '*' && buf[i] == '/') || (c == ':' && buf[i] == ':'))) {
                i++;
            }
        }
        if (len == cap) {
            uint32_t *nt;
            cap *= 2u;
            nt = (uint32_t *)realloc(toks, cap * sizeof(uint32_t));
            if (!nt) { free(toks); free(buf); return -1; }
            toks = nt;
        }
        toks[len++] = fnv1a_tok(buf + start, i - start);
    }

    free(buf);
    out->data = toks;
    out->len = len;
    out->bytes = nread;
    return 0;
}

static void bench_decode_workload(
    const char *label,
    WexSuffixGraph *sg,
    const TokSeq *primers,
    size_t n_primers,
    const TokSeq *target,
    size_t prompt_frac_num,
    size_t prompt_frac_den) {

    const uint32_t ks[3] = {4u, 8u, 16u};
    size_t prompt_len = (target->len * prompt_frac_num) / prompt_frac_den;
    uint32_t *recon = (uint32_t *)malloc(target->len * sizeof(uint32_t));
    size_t ki, p;

    CHECK(recon != NULL);
    if (prompt_len < 16u) prompt_len = 16u;
    if (prompt_len >= target->len) prompt_len = target->len / 2u;

    printf("  [%s] total=%zu tok (prompt=%zu, eval=%zu, %.2f B/tok)\n",
           label, target->len, prompt_len, target->len - prompt_len,
           (double)target->bytes / (double)target->len);

    for (ki = 0u; ki < 3u; ki++) {
        uint32_t max_k = ks[ki];
        uint32_t draft[WEX_SG_MAX_DRAFT];
        float conf[WEX_SG_MAX_DRAFT];
        size_t pos = prompt_len;
        uint64_t steps = 0u;
        uint64_t total_proposed = 0u;
        uint64_t total_accepted = 0u;
        double draft_sec = 0.0;

        wex_sg_reset(sg);
        for (p = 0u; p < n_primers; p++) {
            wex_sg_ingest(sg, primers[p].data, primers[p].len);
            wex_sg_break_context(sg);
        }
        wex_sg_ingest(sg, target->data, prompt_len);
        memcpy(recon, target->data, prompt_len * sizeof(uint32_t));

        while (pos < target->len) {
            double t0 = now_sec();
            uint32_t nd = wex_sg_draft(sg, recon, pos, max_k, draft, conf);
            double t1 = now_sec();
            uint32_t acc;
            uint32_t commit;

            draft_sec += (t1 - t0);
            acc = wex_sg_verify_lossless(draft, nd, target->data + pos, target->len - pos);

            /* Commit accepted draft tokens + 1 exact target model token (100% lossless). */
            commit = acc;
            if (pos + (size_t)commit < target->len) commit++;
            memcpy(recon + pos, target->data + pos, (size_t)commit * sizeof(uint32_t));
            wex_sg_ingest(sg, recon + pos, (size_t)commit);

            total_proposed += (uint64_t)nd;
            total_accepted += (uint64_t)acc;
            steps++;
            pos += (size_t)commit;
        }

        /* Strict 100% lossless verification: reconstructed token stream == ground truth. */
        CHECK(memcmp(recon, target->data, target->len * sizeof(uint32_t)) == 0);

        {
            double ns_step = (draft_sec * 1e9) / (double)steps;
            double prop_step = (double)total_proposed / (double)steps;
            double acc_step = (double)total_accepted / (double)steps;
            double tok_fwd = (double)(target->len - prompt_len) / (double)steps;
            printf("    k=%2u: steps=%5llu | draft=%5.1f ns/step | prop=%5.2f | acc=%5.2f tok/step | tok/fwd=%5.2fx | cyc_brk=%llu | lossless=EXACT\n",
                   max_k,
                   (unsigned long long)steps,
                   ns_step,
                   prop_step,
                   acc_step,
                   tok_fwd,
                   (unsigned long long)sg->stats.cycle_breaks);
            if (max_k == 16u) {
                uint64_t tot_ord = 0u;
                uint32_t o;
                for (o = WEX_SG_MIN_ORDER; o <= WEX_SG_MAX_ORDER; o++) tot_ord += sg->stats.order_hits[o];
                if (tot_ord > 0u) {
                    printf("          order hits (k=16):");
                    for (o = WEX_SG_MIN_ORDER; o <= WEX_SG_MAX_ORDER; o++) {
                        printf(" o%u=%.1f%%", o, 100.0 * (double)sg->stats.order_hits[o] / (double)tot_ord);
                    }
                    printf(" (evictions=%llu)\n", (unsigned long long)sg->stats.evictions);
                }
            }
        }
    }

    free(recon);
}

int main(void) {
    printf("=== #4a WEX Suffix / Token-Transition Graph Drafter ===\n");
    printf("WexSgSlot size: %zu bytes | orders: %u..%u | probe_len: %u | max_draft: %u\n",
           sizeof(WexSgSlot), WEX_SG_MIN_ORDER, WEX_SG_MAX_ORDER, WEX_SG_PROBE_LEN, WEX_SG_MAX_DRAFT);

    /* 1. Unit tests */
    test_edge_cases();
    test_exact_match_and_incremental();
    test_order_fallback();
    test_recency_weighting();
    test_collision_and_eviction_safety();
    test_cycle_prevention();
    printf("Unit tests: ALL PASSED (6/6: edge_cases, exact+incremental, order_fallback, recency, collision+eviction, cycle_guard)\n\n");

    /* 2. Realistic corpus benchmarks on actual Wex-WRN2 source/doc/JSON files */
    {
        const char *paths[4] = {
            "c/wex4.h",
            "wnr4/wnr4.h",
            "docs/WNR4-SPEC.md",
            "wex4/research/wnr4-record/results.json"
        };
        const char *alt_paths[4] = {
            "../../../c/wex4.h",
            "../../../wnr4/wnr4.h",
            "../../../docs/WNR4-SPEC.md",
            "../../../wex4/research/wnr4-record/results.json"
        };
        TokSeq seqs[4];
        size_t i, total_toks = 0u, total_bytes = 0u;
        size_t arena_bytes = wex_sg_arena_bytes(18u); /* 262,144 slots = 8.0 MiB fixed arena */
        void *arena = malloc(arena_bytes);
        WexSuffixGraph sg;

        CHECK(arena != NULL);
        CHECK(wex_sg_init(&sg, arena, arena_bytes) == 0);

        for (i = 0u; i < 4u; i++) {
            if (load_and_tokenize(paths[i], &seqs[i]) != 0) {
                CHECK(load_and_tokenize(alt_paths[i], &seqs[i]) == 0);
            }
            total_toks += seqs[i].len;
            total_bytes += seqs[i].bytes;
        }

        printf("Corpus loaded (4 files): %zu bytes -> %zu tokens (%.2f B/tok), arena=%.2f MiB (%u slots, zero decode malloc)\n",
               total_bytes, total_toks, (double)total_bytes / (double)total_toks,
               (double)arena_bytes / (1024.0 * 1024.0), sg.cap);

        /* 2a. Ingestion speed benchmark (10 reps, report best & median) */
        {
            double times[10];
            int r, a, b;
            for (r = 0; r < 10; r++) {
                double t0, t1;
                wex_sg_reset(&sg);
                t0 = now_sec();
                for (i = 0u; i < 4u; i++) {
                    wex_sg_ingest(&sg, seqs[i].data, seqs[i].len);
                    wex_sg_break_context(&sg);
                }
                t1 = now_sec();
                times[r] = t1 - t0;
            }
            for (a = 0; a < 10; a++) {
                for (b = a + 1; b < 10; b++) {
                    if (times[b] < times[a]) { double tmp = times[a]; times[a] = times[b]; times[b] = tmp; }
                }
            }
            {
                double med = times[5];
                double mtps = ((double)total_toks / med) / 1e6;
                double ns_tok = (med * 1e9) / (double)total_toks;
                printf("Ingestion speed (median of 10, orders 2..8): %.2f M tok/s (%.1f ns/tok, %.2f ms for %zu tok)\n",
                       mtps, ns_tok, med * 1e3, total_toks);
            }
        }

        /* 2b. Dedicated hot-loop draft latency (amortized over 200,000 queries on indexed corpus) */
        {
            const uint32_t ks[3] = {4u, 8u, 16u};
            uint32_t ki;
            volatile uint64_t sink = 0u;
            printf("Hot-loop draft latency (200k queries on indexed 4-file corpus):\n");
            for (ki = 0u; ki < 3u; ki++) {
                uint32_t max_k = ks[ki];
                uint32_t draft[WEX_SG_MAX_DRAFT];
                float conf[WEX_SG_MAX_DRAFT];
                uint32_t q;
                uint64_t prop = 0u;
                double t0 = now_sec();
                for (q = 0u; q < 200000u; q++) {
                    size_t off = (size_t)(q * 131u) % (seqs[0].len - 16u);
                    uint32_t nd = wex_sg_draft(&sg, seqs[0].data + off, 16u, max_k, draft, conf);
                    prop += nd;
                    if (nd) sink += draft[0];
                }
                {
                    double dt = now_sec() - t0;
                    printf("  k=%2u: %5.1f ns/call (%5.1f ns/drafted_tok, mean_prop=%.2f)\n",
                           max_k, (dt * 1e9) / 200000.0, (dt * 1e9) / (double)(prop ? prop : 1u),
                           (double)prop / 200000.0);
                }
            }
            (void)sink;
        }
        printf("\n");

        /* 2c. Exact lossless speculative decode across real repo files */
        printf("Lossless Speculative Decoding Benchmarks (draft -> exact verify -> commit acc+1 -> ingest):\n");
        bench_decode_workload("c/wex4.h (self-context)", &sg, NULL, 0u, &seqs[0], 1u, 4u);
        bench_decode_workload("wnr4/wnr4.h (self-context)", &sg, NULL, 0u, &seqs[1], 1u, 4u);
        bench_decode_workload("docs/WNR4-SPEC.md (self-context)", &sg, NULL, 0u, &seqs[2], 1u, 4u);
        bench_decode_workload("results.json (self-context)", &sg, NULL, 0u, &seqs[3], 1u, 4u);

        /* Workspace-primed coding scenario: ingest wnr4/wnr4.h + docs/WNR4-SPEC.md + c/wex4.h as repo context,
         * then edit/regenerate second half of wnr4/wnr4.h and c/wex4.h (simulating realistic IDE/agent code edits). */
        {
            TokSeq ws[2] = {seqs[0], seqs[2]};
            bench_decode_workload("wnr4/wnr4.h (workspace-primed: c/wex4.h + WNR4-SPEC.md)", &sg, ws, 2u, &seqs[1], 1u, 2u);
        }
        {
            /* Repeat-edit / refactor scenario: workspace already contains the file being edited/reviewed. */
            TokSeq ws_edit[3] = {seqs[0], seqs[1], seqs[2]};
            bench_decode_workload("wnr4/wnr4.h (refactor/edit: file in workspace)", &sg, ws_edit, 3u, &seqs[1], 1u, 8u);
        }

        for (i = 0u; i < 4u; i++) free(seqs[i].data);
        free(arena);
    }

    printf("\nALL OK\n");
    return 0;
}
