/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* Unit tests and realistic multi-domain MoE inference A/B benchmark for
 * wex_route_graph.h (#1 Multi-hop prefetch, #2 God-node pinning + community
 * eviction, and WRG1 binary persistence).
 *
 * Build:
 *   gcc -std=c99 -O3 -Wall -Wextra -Werror bench_moe_graph.c -o bench_moe_graph.exe
 */
#include "wex_route_graph.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
static double now_sec(void) {
    static LARGE_INTEGER freq;
    LARGE_INTEGER t;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}
#else
#include <time.h>
static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}
#endif

/* Deterministic SplitMix64 PRNG */
static uint64_t g_rng_state = UINT64_C(0x20261202CAFEBABE);
static uint64_t rng_next(void) {
    uint64_t z = (g_rng_state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}
static uint32_t rng_u32(uint32_t bound) {
    return (uint32_t)(rng_next() % (uint64_t)bound);
}

#define CHECK(cond, msg)                                                          \
    do {                                                                          \
        if (!(cond)) {                                                            \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));     \
            exit(1);                                                              \
        }                                                                         \
    } while (0)

/* ============================================================================
 * PART 1: EXHAUSTIVE UNIT TESTS
 * ============================================================================ */

static void test_bounds_safety(void) {
    WexRouteGraph rg;
    uint32_t dummy_e[4] = {0, 1, 999, 2};
    uint32_t out[8];
    uint32_t res[2] = {0, 1};
    uint64_t lu[2] = {10, 20};

    CHECK(wex_rg_init(NULL, 4, 8) == WEX_RG_E_ARG, "init NULL");
    CHECK(wex_rg_init(&rg, 0, 8) == WEX_RG_E_ARG, "init 0 layers");
    CHECK(wex_rg_init(&rg, 4, 0) == WEX_RG_E_ARG, "init 0 experts");
    CHECK(wex_rg_init(&rg, 70000, 4) == WEX_RG_E_ARG, "init >65535 layers");
    CHECK(wex_rg_init(&rg, 4, 8) == WEX_RG_OK, "init valid");

    /* Safe no-ops on invalid arguments */
    wex_rg_observe_wave(NULL, 0, dummy_e, 4);
    wex_rg_observe_wave(&rg, 0, NULL, 4);
    wex_rg_observe_wave(&rg, 0, dummy_e, 0);
    wex_rg_observe_wave(&rg, 99, dummy_e, 4);
    wex_rg_observe_wave(&rg, 0, dummy_e, 4); /* ignores out-of-range expert 999 */
    CHECK(rg.node_hits[0] == 1 && rg.node_hits[1] == 1 && rg.node_hits[2] == 1, "valid experts recorded");

    CHECK(wex_rg_predict_prefetch(NULL, 0, dummy_e, 4, 3, 0, out, 8) == 0, "predict NULL rg");
    CHECK(wex_rg_predict_prefetch(&rg, 0, NULL, 4, 3, 0, out, 8) == 0, "predict NULL experts");
    CHECK(wex_rg_predict_prefetch(&rg, 0, dummy_e, 0, 3, 0, out, 8) == 0, "predict k=0");
    CHECK(wex_rg_predict_prefetch(&rg, 0, dummy_e, 4, 0, 0, out, 8) == 0, "predict horizon=0");
    CHECK(wex_rg_predict_prefetch(&rg, 0, dummy_e, 4, 3, 0, NULL, 8) == 0, "predict NULL out");
    CHECK(wex_rg_predict_prefetch(&rg, 0, dummy_e, 4, 3, 0, out, 0) == 0, "predict max_out=0");
    CHECK(wex_rg_predict_prefetch(&rg, 99, dummy_e, 4, 3, 0, out, 8) == 0, "predict oob layer");

    CHECK(wex_rg_top_god_nodes(NULL, out, 4) == 0, "god NULL");
    CHECK(wex_rg_top_god_nodes(&rg, out, 0) == 0, "god max_pin=0");
    CHECK(wex_rg_evict_victim(NULL, res, lu, 2, 100) == -1, "evict NULL rg");
    CHECK(wex_rg_evict_victim(&rg, res, lu, 0, 100) == -1, "evict n=0");
    CHECK(wex_rg_evict_victim(&rg, NULL, lu, 2, 100) == -1, "evict NULL recs");

    wex_rg_free(&rg);
    printf("[PASS] unit: bounds safety & argument validation\n");
}

static void test_multihop_predict(void) {
    WexRouteGraph rg;
    uint32_t out[16];
    uint32_t t, n, i, found_h1 = 0, found_h2 = 0, found_h3 = 0;

    CHECK(wex_rg_init(&rg, 8, 32) == WEX_RG_OK, "init 8x32");

    /* Train two distinct deterministic chains + stress decay (>2000 tokens) */
    for (t = 0; t < 2200u; t++) {
        uint32_t base = (t & 1u) ? 16u : 0u;
        uint32_t L;
        wex_rg_begin_token(&rg);
        for (L = 0; L < 8u; L++) {
            uint32_t e[2];
            e[0] = base + ((L * 2u) % 16u);
            e[1] = base + ((L * 2u + 1u) % 16u);
            wex_rg_observe_wave(&rg, L, e, 2u);
        }
    }

    /* Predict from layer 1 of chain 0: expects L2:{4,5}, L3:{6,7}, L4:{8,9} */
    {
        uint32_t cur[2] = {2u, 3u};
        n = wex_rg_predict_prefetch(&rg, 1u, cur, 2u, 3u, 200u, out, 16u);
        CHECK(n == 6u, "expected exactly 6 high-confidence multi-hop targets");
        /* Ensure deduplication */
        for (i = 0; i < n; i++) {
            uint32_t j;
            for (j = i + 1u; j < n; j++) CHECK(out[i] != out[j], "duplicate prediction");
            if (out[i] == wex_rg_node_id(&rg, 2u, 4u) || out[i] == wex_rg_node_id(&rg, 2u, 5u)) found_h1++;
            if (out[i] == wex_rg_node_id(&rg, 3u, 6u) || out[i] == wex_rg_node_id(&rg, 3u, 7u)) found_h2++;
            if (out[i] == wex_rg_node_id(&rg, 4u, 8u) || out[i] == wex_rg_node_id(&rg, 4u, 9u)) found_h3++;
        }
        CHECK(found_h1 == 2u && found_h2 == 2u && found_h3 == 2u, "all 3 hops predicted accurately");
    }

    /* Horizon=1 returns only layer 2 */
    {
        uint32_t cur[2] = {2u, 3u};
        n = wex_rg_predict_prefetch(&rg, 1u, cur, 2u, 1u, 200u, out, 16u);
        CHECK(n == 2u, "horizon=1 count");
        for (i = 0; i < n; i++) CHECK(wex_rg_node_layer(&rg, out[i]) == 2u, "horizon=1 layer");
    }

    wex_rg_free(&rg);
    printf("[PASS] unit: multi-hop L+1..L+3 prediction, dedup, confidence & integer decay\n");
}

static void test_communities_god_nodes_and_eviction(void) {
    WexRouteGraph rg;
    const uint32_t L_CNT = 6u, E_CNT = 32u, N_DOM = 4u;
    uint32_t tok, L, d, e;

    /* Per layer: experts 0..1 = cross-domain god nodes; 2..31 partitioned into 4 domains */
    CHECK(wex_rg_init(&rg, L_CNT, E_CNT) == WEX_RG_OK, "init 6x32");
    for (tok = 0; tok < 600u; tok++) {
        d = tok % N_DOM;
        wex_rg_begin_token(&rg);
        for (L = 0; L < L_CNT; L++) {
            uint32_t wave[6];
            uint32_t dom_start = 2u + d * 7u; /* 7 specialists per domain */
            wave[0] = 0u; /* god node 0 */
            wave[1] = 1u; /* god node 1 */
            wave[2] = dom_start + (rng_u32(7u));
            wave[3] = dom_start + ((wave[2] - dom_start + 1u) % 7u);
            wave[4] = dom_start + ((wave[2] - dom_start + 2u) % 7u);
            wave[5] = dom_start + ((wave[2] - dom_start + 3u) % 7u);
            wex_rg_observe_wave(&rg, L, wave, 6u);
        }
    }

    wex_rg_rebuild_communities(&rg, 24u);
    CHECK(rg.num_comms >= 4u, "recovered at least 4 communities");

    /* Check community purity of domain specialists across all layers */
    {
        uint32_t pure_hits = 0u, total_spec = 0u;
        for (d = 0; d < N_DOM; d++) {
            uint32_t counts[WEX_RG_MAX_COMMS];
            uint32_t best = 0u, c;
            memset(counts, 0, sizeof(counts));
            for (L = 0; L < L_CNT; L++) {
                for (e = 2u + d * 7u; e < 2u + (d + 1u) * 7u; e++) {
                    counts[rg.comm_id[wex_rg_node_id(&rg, L, e)]]++;
                    total_spec++;
                }
            }
            for (c = 0; c < rg.num_comms; c++) if (counts[c] > best) best = counts[c];
            pure_hits += best;
        }
        CHECK((double)pure_hits / (double)total_spec >= 0.90, "planted domain community purity >= 90%");
    }

    /* Check top 12 god nodes (2 per layer * 6 layers) are the planted bridge experts {0, 1} */
    {
        uint32_t god_recs[12];
        uint32_t ng = wex_rg_top_god_nodes(&rg, god_recs, 12u);
        uint32_t true_gods = 0u, i;
        CHECK(ng == 12u, "top 12 god nodes returned");
        for (i = 0; i < ng; i++) {
            uint32_t ex = wex_rg_node_expert(&rg, god_recs[i]);
            if (ex == 0u || ex == 1u) true_gods++;
        }
        CHECK(true_gods == 12u, "all 12 planted cross-domain bridge god nodes ranked top-12");
        wex_rg_set_pinned(&rg, god_recs, ng);
    }

    /* Verify active community switches cleanly between domain 0 and domain 2 */
    {
        uint32_t c_dom0, c_dom2;
        for (tok = 0; tok < 4u; tok++) {
            wex_rg_begin_token(&rg);
            for (L = 0; L < L_CNT; L++) {
                uint32_t w0[4] = {0u, 2u, 3u, 4u};
                wex_rg_observe_wave(&rg, L, w0, 4u);
            }
        }
        c_dom0 = wex_rg_active_community(&rg);

        for (tok = 0; tok < 4u; tok++) {
            wex_rg_begin_token(&rg);
            for (L = 0; L < L_CNT; L++) {
                uint32_t w2[4] = {0u, 16u, 17u, 18u};
                wex_rg_observe_wave(&rg, L, w2, 4u);
            }
        }
        c_dom2 = wex_rg_active_community(&rg);
        CHECK(c_dom0 != c_dom2, "active community tracks domain shift");

        /* Test eviction victim: pinned god node (oldest=1), active dom2 (age=50), stale dom0 (age=10) */
        {
            uint32_t resident[3];
            uint64_t last_u[3] = {1u, 50u, 90u}; /* slot 0 oldest (pinned), slot 1 active dom2, slot 2 stale dom0 (youngest!) */
            int32_t victim;
            resident[0] = wex_rg_node_id(&rg, 0u, 0u);  /* pinned god node */
            resident[1] = wex_rg_node_id(&rg, 0u, 16u); /* active dom2 */
            resident[2] = wex_rg_node_id(&rg, 0u, 2u);  /* stale dom0 */
            victim = wex_rg_evict_victim(&rg, resident, last_u, 3u, 100u);
            CHECK(victim == 2, "evicts out-of-domain expert before active-community and pinned god node");

            /* When only pinned & active remain, evict active (never pinned) */
            victim = wex_rg_evict_victim(&rg, resident, last_u, 2u, 100u);
            CHECK(victim == 1, "protects pinned god node over active community");
        }
    }

    wex_rg_free(&rg);
    printf("[PASS] unit: community detection, bridge god-node ranking, active domain & tiered eviction\n");
}

static void test_wrg1_persistence_and_corruption(void) {
    WexRouteGraph rg, loaded;
    size_t sz, written = 0u;
    unsigned char *buf, *mut;
    uint32_t out1[8], out2[8], n1, n2;

    CHECK(wex_rg_init(&rg, 4u, 16u) == WEX_RG_OK, "init 4x16");
    {
        uint32_t t;
        for (t = 0; t < 40u; t++) {
            uint32_t w0[2] = {0u, 1u}, w1[2] = {2u, 3u}, w2[2] = {4u, 5u}, w3[2] = {6u, 7u};
            wex_rg_begin_token(&rg);
            wex_rg_observe_wave(&rg, 0u, w0, 2u);
            wex_rg_observe_wave(&rg, 1u, w1, 2u);
            wex_rg_observe_wave(&rg, 2u, w2, 2u);
            wex_rg_observe_wave(&rg, 3u, w3, 2u);
        }
        wex_rg_rebuild_communities(&rg, 16u);
        wex_rg_set_pinned(&rg, out1, wex_rg_top_god_nodes(&rg, out1, 4u));
    }

    sz = wex_rg_serialized_size(&rg);
    CHECK(sz > WEX_RG_HEADER_BYTES + 4u, "serialized size > header");
    buf = (unsigned char *)malloc(sz);
    mut = (unsigned char *)malloc(sz);
    CHECK(buf && mut, "alloc test buffers");

    CHECK(wex_rg_save_buf(&rg, buf, sz - 1u, &written) == WEX_RG_E_CAP, "refuse too-small buffer");
    CHECK(wex_rg_save_buf(&rg, buf, sz, &written) == WEX_RG_OK && written == sz, "save_buf ok");
    CHECK(memcmp(buf, "WRG1", 4u) == 0, "WRG1 magic bytes");

    memset(&loaded, 0, sizeof(loaded));
    CHECK(wex_rg_load_buf(&loaded, buf, sz) == WEX_RG_OK, "load_buf ok");
    CHECK(loaded.num_layers == rg.num_layers && loaded.num_experts == rg.num_experts, "geometry match");
    CHECK(memcmp(loaded.comm_id, rg.comm_id, rg.num_nodes * sizeof(uint16_t)) == 0, "comm_id exact");
    CHECK(memcmp(loaded.god_score, rg.god_score, rg.num_nodes * sizeof(uint32_t)) == 0, "god_score exact");
    CHECK(memcmp(loaded.pinned, rg.pinned, rg.num_nodes) == 0, "pinned exact");
    {
        uint32_t q[2] = {0u, 1u};
        n1 = wex_rg_predict_prefetch(&rg, 0u, q, 2u, 3u, 64u, out1, 8u);
        n2 = wex_rg_predict_prefetch(&loaded, 0u, q, 2u, 3u, 64u, out2, 8u);
        CHECK(n1 == n2 && memcmp(out1, out2, n1 * sizeof(uint32_t)) == 0, "predictions match after load");
    }

    /* Corruption refusals */
    CHECK(wex_rg_load_buf(&loaded, buf, 10u) == WEX_RG_E_FORMAT, "refuse tiny blob");
    CHECK(wex_rg_load_buf(&loaded, buf, sz - 1u) == WEX_RG_E_FORMAT, "refuse truncated blob");

    memcpy(mut, buf, sz); mut[0] = 'X';
    CHECK(wex_rg_load_buf(&loaded, mut, sz) == WEX_RG_E_FORMAT, "refuse bad magic");

    memcpy(mut, buf, sz); mut[4] = 99;
    CHECK(wex_rg_load_buf(&loaded, mut, sz) == WEX_RG_E_FORMAT, "refuse bad version");

    memcpy(mut, buf, sz); mut[sz - 1u] ^= 0x01u;
    CHECK(wex_rg_load_buf(&loaded, mut, sz) == WEX_RG_E_CRC, "refuse corrupted checksum");

    memcpy(mut, buf, sz); mut[WEX_RG_HEADER_BYTES + 17u] ^= 0x40u;
    CHECK(wex_rg_load_buf(&loaded, mut, sz) == WEX_RG_E_CRC, "refuse body bit-flip");

    /* Recompute checksum with invalid edge expert (>= num_experts): must still refuse */
    memcpy(mut, buf, sz);
    {
        size_t trans_off = WEX_RG_HEADER_BYTES + (size_t)rg.num_nodes * (13u + WEX_RG_MAX_HOPS * 2u);
        wex_rg_wr16_(mut + trans_off, 1234u); /* >= 16 */
        wex_rg_wr32_(mut + sz - 4u, wex_rg_fnv1a_(mut, sz - 4u));
        CHECK(wex_rg_load_buf(&loaded, mut, sz) == WEX_RG_E_FORMAT, "refuse oob edge expert");
    }

    free(buf);
    free(mut);
    wex_rg_free(&loaded);
    wex_rg_free(&rg);
    printf("[PASS] unit: WRG1 binary save/load round-trip & corruption refusals\n");
}

/* ============================================================================
 * PART 2: REALISTIC MULTI-DOMAIN MoE SIMULATION & A/B BENCHMARK
 * ============================================================================ */

typedef struct {
    uint32_t layers;
    uint32_t experts;
    uint32_t top_k;
    uint32_t num_domains;
    uint32_t god_per_layer;   /* shared cross-domain hubs per layer */
    uint32_t chains_per_dom;  /* pathways per domain (models prompt/syntax sub-modes) */
    /* Per (layer, domain, chain, slot) -> expert id */
    uint32_t *chain_map;
    uint32_t *god_map;
} MoeWorkload;

static void workload_init(MoeWorkload *w, uint32_t layers, uint32_t experts, uint32_t top_k) {
    uint32_t L, d, c, s;
    w->layers = layers;
    w->experts = experts;
    w->top_k = top_k;
    w->num_domains = 4u;     /* 0:code, 1:prose, 2:math, 3:json */
    w->god_per_layer = (experts >= 256u) ? 6u : 4u;
    w->chains_per_dom = 3u;
    w->chain_map = (uint32_t *)malloc((size_t)layers * w->num_domains * w->chains_per_dom * top_k * sizeof(uint32_t));
    w->god_map   = (uint32_t *)malloc((size_t)layers * w->god_per_layer * sizeof(uint32_t));
    CHECK(w->chain_map && w->god_map, "alloc workload");

    for (L = 0; L < layers; L++) {
        /* Scatter god nodes & domain experts across the ID space (realistic unsorted checkpoint) */
        uint32_t perm[512];
        uint32_t i, cur = 0u;
        CHECK(experts <= 512u, "experts <= 512");
        for (i = 0; i < experts; i++) perm[i] = i;
        for (i = experts - 1u; i > 0u; i--) {
            uint32_t j = rng_u32(i + 1u);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        for (i = 0; i < w->god_per_layer; i++) w->god_map[L * w->god_per_layer + i] = perm[cur++];

        {
            uint32_t rem = experts - cur;
            uint32_t per_dom = rem / w->num_domains;
            for (d = 0; d < w->num_domains; d++) {
                uint32_t d_base = cur + d * per_dom;
                for (c = 0; c < w->chains_per_dom; c++) {
                    /* Each chain picks overlapping core specialists within domain d */
                    uint32_t stride = (per_dom > 8u) ? (per_dom / w->chains_per_dom) : 1u;
                    for (s = 0; s < top_k; s++) {
                        uint32_t idx = (c * stride + s * 2u) % per_dom;
                        w->chain_map[((L * w->num_domains + d) * w->chains_per_dom + c) * top_k + s] =
                            perm[d_base + idx];
                    }
                }
            }
        }
    }
}

static void workload_free(MoeWorkload *w) {
    free(w->chain_map);
    free(w->god_map);
    memset(w, 0, sizeof(*w));
}

/* Generate one token's layer-by-layer active expert trace: trace[L * top_k + j] */
static void workload_sample_token(const MoeWorkload *w, uint32_t domain, uint32_t *trace_out) {
    /* A token follows one dominant pathway within its domain with realistic stochasticity:
     * - 2 shared god-node hubs active in ~85% of layers
     * - 5 domain pathway experts (strong L -> L+1, L+2, L+3 correlation)
     * - 1 stochastic exploratory expert (~12.5% noise across the layer) */
    uint32_t chain = rng_u32(w->chains_per_dom);
    uint32_t L;
    for (L = 0; L < w->layers; L++) {
        uint32_t *dst = trace_out + (size_t)L * w->top_k;
        uint32_t cnt = 0u, attempt = 0u;
        const uint32_t *ch = w->chain_map +
            (((size_t)L * w->num_domains + domain) * w->chains_per_dom + chain) * w->top_k;
        const uint32_t *gods = w->god_map + (size_t)L * w->god_per_layer;

        /* 1. 2 god nodes (high cross-domain frequency) */
        if (rng_u32(100u) < 90u && cnt < w->top_k) dst[cnt++] = gods[rng_u32(w->god_per_layer)];
        if (rng_u32(100u) < 85u && cnt < w->top_k) {
            uint32_t g2 = gods[rng_u32(w->god_per_layer)];
            if (cnt == 0u || g2 != dst[0]) dst[cnt++] = g2;
        }
        /* 2. Domain chain specialists (correlated across L -> L+1, L+2, L+3) */
        for (attempt = 0; attempt < w->top_k && cnt + 1u < w->top_k; attempt++) {
            uint32_t cand = ch[attempt];
            uint32_t dup = 0u, j;
            if (rng_u32(100u) < 12u) continue; /* slight dropout */
            for (j = 0; j < cnt; j++) if (dst[j] == cand) { dup = 1u; break; }
            if (!dup) dst[cnt++] = cand;
        }
        /* 3. Remaining slot(s): stochastic exploration */
        while (cnt < w->top_k) {
            uint32_t cand = (rng_u32(100u) < 60u) ? ch[rng_u32(w->top_k)] : rng_u32(w->experts);
            uint32_t dup = 0u, j;
            for (j = 0; j < cnt; j++) if (dst[j] == cand) { dup = 1u; break; }
            if (!dup) dst[cnt++] = cand;
        }
    }
}

/* Simple exact cache simulator supporting LRU, LFU, and Graph (God-Node Pin + Community Evict) */
typedef enum { POL_LRU = 0, POL_LFU = 1, POL_GRAPH = 2 } CachePolicy;

typedef struct {
    CachePolicy pol;
    uint32_t cap;
    uint32_t count;
    uint32_t num_nodes;
    uint32_t *slot_rec;     /* [cap] */
    uint64_t *slot_lu;      /* [cap] */
    uint32_t *slot_freq;    /* [cap] for LFU */
    int32_t  *rec_to_slot;  /* [num_nodes], -1 if not resident */
    uint64_t tick;
    uint64_t hits;
    uint64_t misses;
    const WexRouteGraph *rg;
} CacheSim;

static void cache_init(CacheSim *c, CachePolicy pol, uint32_t cap, uint32_t num_nodes, const WexRouteGraph *rg) {
    uint32_t i;
    c->pol = pol;
    c->cap = cap;
    c->count = 0u;
    c->num_nodes = num_nodes;
    c->slot_rec    = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    c->slot_lu     = (uint64_t *)malloc((size_t)cap * sizeof(uint64_t));
    c->slot_freq   = (uint32_t *)malloc((size_t)cap * sizeof(uint32_t));
    c->rec_to_slot = (int32_t *)malloc((size_t)num_nodes * sizeof(int32_t));
    CHECK(c->slot_rec && c->slot_lu && c->slot_freq && c->rec_to_slot, "alloc cache");
    for (i = 0; i < num_nodes; i++) c->rec_to_slot[i] = -1;
    c->tick = 0u;
    c->hits = 0u;
    c->misses = 0u;
    c->rg = rg;
}

static void cache_free(CacheSim *c) {
    free(c->slot_rec);
    free(c->slot_lu);
    free(c->slot_freq);
    free(c->rec_to_slot);
}

static void cache_preload(CacheSim *c, const uint32_t *recs, uint32_t n) {
    uint32_t i;
    for (i = 0; i < n && c->count < c->cap; i++) {
        uint32_t rec = recs[i];
        if (rec >= c->num_nodes || c->rec_to_slot[rec] >= 0) continue;
        uint32_t s = c->count++;
        c->slot_rec[s] = rec;
        c->slot_lu[s] = ++c->tick;
        c->slot_freq[s] = 1u;
        c->rec_to_slot[rec] = (int32_t)s;
    }
}

/* Returns 1 on hit, 0 on miss */
static int cache_access(CacheSim *c, uint32_t rec) {
    int32_t slot;
    c->tick++;
    slot = c->rec_to_slot[rec];
    if (slot >= 0) {
        c->hits++;
        c->slot_lu[slot] = c->tick;
        c->slot_freq[slot]++;
        return 1;
    }
    c->misses++;
    if (c->count < c->cap) {
        uint32_t s = c->count++;
        c->slot_rec[s] = rec;
        c->slot_lu[s] = c->tick;
        c->slot_freq[s] = 1u;
        c->rec_to_slot[rec] = (int32_t)s;
        return 0;
    }
    /* Choose eviction victim */
    {
        int32_t vic = 0;
        uint32_t i;
        if (c->pol == POL_LRU) {
            uint64_t min_lu = c->slot_lu[0];
            for (i = 1u; i < c->cap; i++) {
                if (c->slot_lu[i] < min_lu) { min_lu = c->slot_lu[i]; vic = (int32_t)i; }
            }
        } else if (c->pol == POL_LFU) {
            uint32_t min_f = c->slot_freq[0];
            uint64_t min_lu = c->slot_lu[0];
            for (i = 1u; i < c->cap; i++) {
                if (c->slot_freq[i] < min_f ||
                    (c->slot_freq[i] == min_f && c->slot_lu[i] < min_lu)) {
                    min_f = c->slot_freq[i];
                    min_lu = c->slot_lu[i];
                    vic = (int32_t)i;
                }
            }
        } else {
            vic = wex_rg_evict_victim(c->rg, c->slot_rec, c->slot_lu, c->cap, c->tick);
            if (vic < 0) vic = 0;
        }
        c->rec_to_slot[c->slot_rec[vic]] = -1;
        c->slot_rec[vic] = rec;
        c->slot_lu[vic] = c->tick;
        c->slot_freq[vic] = 1u;
        c->rec_to_slot[rec] = vic;
    }
    return 0;
}

static void run_geometry_benchmark(const char *label, uint32_t layers, uint32_t experts,
                                   uint32_t top_k, uint32_t warmup_toks, uint32_t eval_toks) {
    MoeWorkload wl;
    WexRouteGraph rg;
    uint32_t *trace, *eval_traces;
    uint32_t *lfu_layer_counts;
    uint32_t t, L, j;
    double t0, t1, rebuild_ms, obs_ns, pred_ns;
    const uint32_t dom_sched[6] = {0u, 1u, 2u, 3u, 0u, 2u}; /* code->prose->math->JSON->code->math */

    printf("\n====================================================================\n");
    printf("BENCHMARK: %s (%u layers x %u experts = %u nodes, top-%u)\n",
           label, layers, experts, layers * experts, top_k);
    printf("====================================================================\n");

    workload_init(&wl, layers, experts, top_k);
    CHECK(wex_rg_init(&rg, layers, experts) == WEX_RG_OK, "init bench rg");
    trace = (uint32_t *)malloc((size_t)layers * top_k * sizeof(uint32_t));
    eval_traces = (uint32_t *)malloc((size_t)eval_toks * layers * top_k * sizeof(uint32_t));
    lfu_layer_counts = (uint32_t *)calloc((size_t)layers * experts, sizeof(uint32_t));
    CHECK(trace && eval_traces && lfu_layer_counts, "alloc bench traces");

    /* Phase 1: Warmup across all 4 domains */
    for (t = 0; t < warmup_toks; t++) {
        uint32_t dom = (t / (warmup_toks / 4u)) % 4u;
        workload_sample_token(&wl, dom, trace);
        wex_rg_begin_token(&rg);
        for (L = 0; L < layers; L++) {
            const uint32_t *wave = trace + (size_t)L * top_k;
            wex_rg_observe_wave(&rg, L, wave, top_k);
            for (j = 0; j < top_k; j++) lfu_layer_counts[L * experts + wave[j]]++;
        }
    }

    /* Rebuild communities & god nodes (timed, zero malloc!) */
    t0 = now_sec();
    wex_rg_rebuild_communities(&rg, 16u);
    t1 = now_sec();
    rebuild_ms = (t1 - t0) * 1e3;

    /* Pre-generate evaluation traces with sharp domain shifts */
    for (t = 0; t < eval_toks; t++) {
        uint32_t seg = (t * 6u) / eval_toks;
        if (seg >= 6u) seg = 5u;
        workload_sample_token(&wl, dom_sched[seg], eval_traces + (size_t)t * layers * top_k);
    }

    /* ---- Benchmark A: Hot-path Latency (observe_wave + predict_prefetch) ---- */
    {
        uint32_t preds[24];
        uint64_t sink = 0u;
        uint64_t n_waves = (uint64_t)eval_toks * layers;

        t0 = now_sec();
        for (t = 0; t < eval_toks; t++) {
            wex_rg_begin_token(&rg);
            for (L = 0; L < layers; L++) {
                const uint32_t *wave = eval_traces + ((size_t)t * layers + L) * top_k;
                wex_rg_observe_wave(&rg, L, wave, top_k);
            }
        }
        t1 = now_sec();
        obs_ns = ((t1 - t0) * 1e9) / (double)n_waves;

        t0 = now_sec();
        for (t = 0; t < eval_toks; t++) {
            for (L = 0; L < layers; L++) {
                const uint32_t *wave = eval_traces + ((size_t)t * layers + L) * top_k;
                uint32_t np = wex_rg_predict_prefetch(&rg, L, wave, top_k, 3u, 64u, preds, 24u);
                if (np > 0u) sink += preds[0];
            }
        }
        t1 = now_sec();
        pred_ns = ((t1 - t0) * 1e9) / (double)n_waves;
        if (sink == UINT64_MAX) printf("sink\n"); /* prevent DCE */

        printf("Hot-path latency:\n");
        printf("  wex_rg_observe_wave     : %6.1f ns/wave\n", obs_ns);
        printf("  wex_rg_predict_prefetch : %6.1f ns/wave (horizon=1..3, max_out=24)\n", pred_ns);
        printf("  combined hot path       : %6.1f ns/wave (%.3f us/wave)\n",
               obs_ns + pred_ns, (obs_ns + pred_ns) * 1e-3);
        printf("  rebuild_communities     : %6.2f ms (%u communities detected, zero malloc)\n",
               rebuild_ms, rg.num_comms);
    }

    /* ---- Benchmark B: #1 Multi-Hop Prefetch Hit-Rate & NVMe Miss Hiding ---- */
    {
        /* Precompute static top-8 LFU experts per layer for flat LFU prefetcher */
        uint32_t *lfu_top = (uint32_t *)malloc((size_t)layers * top_k * sizeof(uint32_t));
        uint8_t *pf_graph = (uint8_t *)calloc(rg.num_nodes, 1u);
        uint8_t *pf_lfu   = (uint8_t *)calloc(rg.num_nodes, 1u);
        uint64_t total_req = 0u, graph_hit = 0u, lfu_hit = 0u;
        uint64_t hop_req[3] = {0, 0, 0}, hop_hit_g[3] = {0, 0, 0}, hop_hit_l[3] = {0, 0, 0};
        uint64_t demand_misses = 0u, hidden_graph = 0u, hidden_lfu = 0u;
        CacheSim lru_for_pf;
        uint32_t pf_budget = 24u; /* 8 per hop across h=1..3 */

        CHECK(lfu_top && pf_graph && pf_lfu, "alloc prefetch bench");
        for (L = 0; L < layers; L++) {
            uint32_t k_i, e;
            for (k_i = 0; k_i < top_k; k_i++) {
                uint32_t best_e = 0u, best_c = 0u;
                for (e = 0; e < experts; e++) {
                    uint32_t dup = 0u, p;
                    for (p = 0; p < k_i; p++) if (lfu_top[L * top_k + p] == e) { dup = 1u; break; }
                    if (dup) continue;
                    if (lfu_layer_counts[L * experts + e] >= best_c) {
                        best_c = lfu_layer_counts[L * experts + e];
                        best_e = e;
                    }
                }
                lfu_top[L * top_k + k_i] = best_e;
            }
        }

        /* Cache at 25% slot budget to measure true NVMe demand miss hiding */
        cache_init(&lru_for_pf, POL_LRU, rg.num_nodes / 4u, rg.num_nodes, &rg);

        for (t = 0; t < eval_toks; t++) {
            memset(pf_graph, 0, rg.num_nodes);
            memset(pf_lfu, 0, rg.num_nodes);
            for (L = 0; L < layers; L++) {
                const uint32_t *wave = eval_traces + ((size_t)t * layers + L) * top_k;
                uint32_t preds[24], np, i;

                /* Check arrivals at layer L (for L >= 1, prefetched by earlier layers) */
                if (L >= 1u) {
                    for (j = 0; j < top_k; j++) {
                        uint32_t rec = wex_rg_node_id(&rg, L, wave[j]);
                        int cache_hit = cache_access(&lru_for_pf, rec);
                        total_req++;
                        if (pf_graph[rec]) graph_hit++;
                        if (pf_lfu[rec])   lfu_hit++;
                        if (!cache_hit) {
                            demand_misses++;
                            if (pf_graph[rec]) hidden_graph++;
                            if (pf_lfu[rec])   hidden_lfu++;
                        }
                    }
                } else {
                    for (j = 0; j < top_k; j++) {
                        (void)cache_access(&lru_for_pf, wex_rg_node_id(&rg, L, wave[j]));
                    }
                }

                /* Issue multi-hop prefetches for L+1..L+3 from layer L */
                np = wex_rg_predict_prefetch(&rg, L, wave, top_k, 3u, 48u, preds, pf_budget);
                for (i = 0; i < np; i++) {
                    if (preds[i] < rg.num_nodes) pf_graph[preds[i]] = 1u;
                }
                /* Per-hop standalone recall check from layer L directly */
                {
                    uint32_t h;
                    for (h = 1u; h <= 3u && L + h < layers; h++) {
                        const uint32_t *fut = eval_traces + ((size_t)t * layers + (L + h)) * top_k;
                        for (j = 0; j < top_k; j++) {
                            uint32_t frec = wex_rg_node_id(&rg, L + h, fut[j]);
                            uint32_t found = 0u;
                            hop_req[h - 1u]++;
                            for (i = 0; i < np; i++) if (preds[i] == frec) { found = 1u; break; }
                            if (found) hop_hit_g[h - 1u]++;
                            for (i = 0; i < top_k; i++) {
                                if (lfu_top[(L + h) * top_k + i] == fut[j]) { hop_hit_l[h - 1u]++; break; }
                            }
                        }
                    }
                }
                /* Flat LFU prefetcher: issues top-8 per hop L+1..L+3 (equal 24-slot budget) */
                {
                    uint32_t h;
                    for (h = 1u; h <= 3u && L + h < layers; h++) {
                        for (j = 0; j < top_k; j++) {
                            pf_lfu[wex_rg_node_id(&rg, L + h, lfu_top[(L + h) * top_k + j])] = 1u;
                        }
                    }
                }
            }
        }

        printf("\n#1 Multi-Hop Prefetcher (L+1..L+3, budget=%u/wave, domain shifts):\n", pf_budget);
        printf("  No-Prefetch          : recall   0.00%%  | NVMe demand misses hidden:   0.00%%\n");
        printf("  Flat LFU Prefetch    : recall %6.2f%%  | NVMe demand misses hidden: %6.2f%%\n",
               100.0 * (double)lfu_hit / (double)total_req,
               100.0 * (double)hidden_lfu / (double)(demand_misses ? demand_misses : 1u));
        printf("  Graph Multi-Hop      : recall %6.2f%%  | NVMe demand misses hidden: %6.2f%%\n",
               100.0 * (double)graph_hit / (double)total_req,
               100.0 * (double)hidden_graph / (double)(demand_misses ? demand_misses : 1u));
        printf("  Per-hop direct recall: L+1 %.2f%% (LFU %.2f%%) | L+2 %.2f%% (LFU %.2f%%) | L+3 %.2f%% (LFU %.2f%%)\n",
               100.0 * (double)hop_hit_g[0] / (double)hop_req[0],
               100.0 * (double)hop_hit_l[0] / (double)hop_req[0],
               100.0 * (double)hop_hit_g[1] / (double)hop_req[1],
               100.0 * (double)hop_hit_l[1] / (double)hop_req[1],
               100.0 * (double)hop_hit_g[2] / (double)hop_req[2],
               100.0 * (double)hop_hit_l[2] / (double)hop_req[2]);

        cache_free(&lru_for_pf);
        free(lfu_top);
        free(pf_graph);
        free(pf_lfu);
    }

    /* ---- Benchmark C: #2 God-Node Pin + Community Eviction vs LRU vs LFU ---- */
    {
        const uint32_t pcts_v41[3] = {10u, 15u, 20u};
        const uint32_t pcts_q38[3] = {8u, 12u, 18u};
        const uint32_t *pcts = (experts >= 256u) ? pcts_q38 : pcts_v41;
        uint32_t pi;
        printf("\n#2 Cache Miss-Rate across Domain Shifts (code->prose->math->JSON->code->math):\n");
        printf("  %-14s | %-11s | %-11s | %-14s | %-20s\n",
               "Budget (%)", "LRU miss%", "LFU miss%", "Graph miss%", "vs LRU / vs LFU");
        printf("  ---------------+-------------+-------------+----------------+---------------------\n");

        for (pi = 0; pi < 3u; pi++) {
            uint32_t cap = (rg.num_nodes * pcts[pi]) / 100u;
            /* Pin the detected cross-domain god nodes (~god_per_layer * layers, capped at 30% of cache) */
            uint32_t pin_n = wl.god_per_layer * layers;
            uint32_t max_pin = (cap * 30u) / 100u;
            uint32_t *pin_list;
            CacheSim c_lru, c_lfu, c_graph;

            if (pin_n > max_pin) pin_n = max_pin;
            pin_list = (uint32_t *)malloc((size_t)(pin_n ? pin_n : 1u) * sizeof(uint32_t));
            CHECK(pin_list, "alloc pin_list");
            pin_n = wex_rg_top_god_nodes(&rg, pin_list, pin_n);
            wex_rg_set_pinned(&rg, pin_list, pin_n);

            cache_init(&c_lru,   POL_LRU,   cap, rg.num_nodes, &rg);
            cache_init(&c_lfu,   POL_LFU,   cap, rg.num_nodes, &rg);
            cache_init(&c_graph, POL_GRAPH, cap, rg.num_nodes, &rg);
            cache_preload(&c_graph, pin_list, pin_n);

            for (t = 0; t < eval_toks; t++) {
                wex_rg_begin_token(&rg);
                for (L = 0; L < layers; L++) {
                    const uint32_t *wave = eval_traces + ((size_t)t * layers + L) * top_k;
                    wex_rg_observe_wave(&rg, L, wave, top_k);
                    for (j = 0; j < top_k; j++) {
                        uint32_t rec = wex_rg_node_id(&rg, L, wave[j]);
                        (void)cache_access(&c_lru, rec);
                        (void)cache_access(&c_lfu, rec);
                        (void)cache_access(&c_graph, rec);
                    }
                }
            }

            {
                double m_lru = 100.0 * (double)c_lru.misses / (double)(c_lru.hits + c_lru.misses);
                double m_lfu = 100.0 * (double)c_lfu.misses / (double)(c_lfu.hits + c_lfu.misses);
                double m_g   = 100.0 * (double)c_graph.misses / (double)(c_graph.hits + c_graph.misses);
                double delta_lru = 100.0 * (m_g - m_lru) / (m_lru > 0.0 ? m_lru : 1.0);
                double delta_lfu = 100.0 * (m_g - m_lfu) / (m_lfu > 0.0 ? m_lfu : 1.0);
                printf("  %5u (%2u%%)     | %9.2f%%  | %9.2f%%  | %12.2f%%  | %+6.1f%% / %+6.1f%%\n",
                       cap, pcts[pi], m_lru, m_lfu, m_g, delta_lru, delta_lfu);
            }

            cache_free(&c_lru);
            cache_free(&c_lfu);
            cache_free(&c_graph);
            free(pin_list);
        }
    }

    free(trace);
    free(eval_traces);
    free(lfu_layer_counts);
    wex_rg_free(&rg);
    workload_free(&wl);
}

static void export_demo_wrg1(const char *path, uint32_t layers, uint32_t experts) {
    MoeWorkload wl;
    WexRouteGraph rg;
    uint32_t *trace;
    uint32_t t, L;

    workload_init(&wl, layers, experts, 8u);
    CHECK(wex_rg_init(&rg, layers, experts) == WEX_RG_OK, "init demo rg");
    trace = (uint32_t *)malloc((size_t)layers * 8u * sizeof(uint32_t));
    CHECK(trace, "alloc demo trace");

    for (t = 0; t < 320u; t++) {
        workload_sample_token(&wl, (t / 20u) % 4u, trace);
        wex_rg_begin_token(&rg);
        for (L = 0; L < layers; L++) {
            wex_rg_observe_wave(&rg, L, trace + (size_t)L * 8u, 8u);
        }
    }
    wex_rg_rebuild_communities(&rg, 20u);
    {
        uint32_t pins[64];
        uint32_t np = wex_rg_top_god_nodes(&rg, pins, 32u);
        wex_rg_set_pinned(&rg, pins, np);
    }
    CHECK(wex_rg_save(&rg, path) == WEX_RG_OK, "save demo WRG1");
    printf("[OK] exported WRG1 graph (%ux%u, %u communities, %zu bytes) -> %s\n",
           layers, experts, rg.num_comms, wex_rg_serialized_size(&rg), path);

    free(trace);
    wex_rg_free(&rg);
    workload_free(&wl);
}

int main(int argc, char **argv) {
    if (argc == 5 && strcmp(argv[1], "--export-wrg1") == 0) {
        export_demo_wrg1(argv[2], (uint32_t)atoi(argv[3]), (uint32_t)atoi(argv[4]));
        return 0;
    }

    printf("=== WEX Graph-Guided MoE Acceleration Unit Tests & Benchmark ===\n");
    test_bounds_safety();
    test_multihop_predict();
    test_communities_god_nodes_and_eviction();
    test_wrg1_persistence_and_corruption();

    run_geometry_benchmark("V4.1 MoE", 40u, 192u, 8u, 400u, 300u);
    run_geometry_benchmark("Qwen3.8 MoE", 48u, 512u, 8u, 400u, 300u);
    return 0;
}
