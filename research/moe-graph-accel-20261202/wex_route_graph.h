/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
#ifndef WEX_ROUTE_GRAPH_H
#define WEX_ROUTE_GRAPH_H

/* Header-only C99 graph-guided MoE routing accelerator (zero external deps,
 * O(1) hot path, zero malloc during inference):
 *
 *   #1 Multi-hop MoE Transition Graph Prefetcher (L -> L+1, L+2, L+3):
 *      Compact fixed-slot top-K adjacency lists per (layer, expert) with
 *      exact integer EMA decay (no float drift, zero heap allocs).
 *   #2 God-Node VRAM Pinning + Community-Aware Eviction:
 *      Fast modularity-regularized label propagation across intra-layer
 *      co-activations and inter-layer hop-1 transitions, plus Guimera-Amaral
 *      cross-community participation god-node centrality and tiered eviction.
 *   Compact WRG1 binary persistence with FNV-1a 32-bit integrity checksum.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define WEX_RG_MAGIC          UINT32_C(0x31475257) /* "WRG1" */
#define WEX_RG_VERSION        1u
#define WEX_RG_MAX_HOPS       3u
#define WEX_RG_TRANS_SLOTS    8u
#define WEX_RG_COACT_SLOTS    8u
#define WEX_RG_MAX_TOPK       32u
#define WEX_RG_MAX_COMMS      64u
#define WEX_RG_EMPTY_EXPERT   UINT16_C(0xFFFF)
#define WEX_RG_DECAY_THRESH   512u
#define WEX_RG_COACT_THRESH   1024u
#define WEX_RG_MAX_NODES      (1u << 24)
#define WEX_RG_HEADER_BYTES   32u

enum {
    WEX_RG_OK       =  0,
    WEX_RG_E_ARG    = -1,
    WEX_RG_E_OOM    = -2,
    WEX_RG_E_FORMAT = -3,
    WEX_RG_E_CRC    = -4,
    WEX_RG_E_IO     = -5,
    WEX_RG_E_CAP    = -6
};

typedef struct {
    uint16_t expert[WEX_RG_TRANS_SLOTS]; /* target expert ID, or WEX_RG_EMPTY_EXPERT */
    uint16_t weight[WEX_RG_TRANS_SLOTS]; /* integer count, decayed by >> 1 at threshold */
} WexRgAdj8; /* 32 bytes = half cache line, contiguous keys for SIMD auto-vectorization */

typedef struct {
    uint16_t expert;
    uint16_t weight;
} WexRgEdge;

typedef struct {
    uint32_t layer;
    uint32_t k;
    uint16_t experts[WEX_RG_MAX_TOPK];
    uint8_t  valid;
} WexRgWaveHist;

typedef struct {
    uint32_t num_layers;
    uint32_t num_experts;
    uint32_t num_nodes;
    uint32_t num_comms;
    uint32_t active_comm;

    /* Online wave tracking (zero malloc) */
    uint32_t last_layer;
    uint32_t hist_cursor;
    uint32_t wave_counter;
    uint32_t comm_window[WEX_RG_MAX_COMMS];
    WexRgWaveHist hist[WEX_RG_MAX_HOPS];

    /* Single contiguous arena allocated once in wex_rg_init */
    unsigned char *arena;

    /* Transition table: [num_nodes * WEX_RG_MAX_HOPS] of 8-slot SoA adjacency blocks */
    WexRgAdj8 *trans;
    /* Wave observation count per (node, hop): [num_nodes * WEX_RG_MAX_HOPS] */
    uint16_t  *trans_obs;

    /* Intra-layer co-activation table: [num_nodes] of 8-slot SoA adjacency blocks */
    WexRgAdj8 *coact;

    /* Per-node community, centrality, frequency, and pinning state */
    uint16_t  *comm_id;
    uint16_t  *bridge_q8;
    uint32_t  *god_score;
    uint32_t  *node_hits;
    uint8_t   *pinned;

    /* Pre-allocated scratch for zero-malloc wex_rg_rebuild_communities */
    uint32_t  *scratch_label;
    uint32_t  *scratch_deg;
    uint64_t  *scratch_vol;
    uint32_t  *scratch_rev_off;
    uint32_t  *scratch_rev_cur;
    WexRgEdge *scratch_rev_edges;
} WexRouteGraph;

/* ---- Inline addressing helpers ---- */

static inline uint32_t wex_rg_node_id(const WexRouteGraph *rg, uint32_t layer, uint32_t expert) {
    return layer * rg->num_experts + expert;
}

static inline uint32_t wex_rg_node_layer(const WexRouteGraph *rg, uint32_t rec) {
    return rec / rg->num_experts;
}

static inline uint32_t wex_rg_node_expert(const WexRouteGraph *rg, uint32_t rec) {
    return rec % rg->num_experts;
}

static inline uint32_t wex_rg_owner(uint32_t layer, uint32_t expert) {
    return (layer << 16) | (expert & 0xFFFFu);
}

/* ---- Little-endian & FNV-1a helpers ---- */

static inline uint16_t wex_rg_rd16_(const unsigned char *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t wex_rg_rd32_(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void wex_rg_wr16_(unsigned char *p, uint16_t v) {
    p[0] = (unsigned char)(v & 0xFFu);
    p[1] = (unsigned char)((v >> 8) & 0xFFu);
}

static inline void wex_rg_wr32_(unsigned char *p, uint32_t v) {
    p[0] = (unsigned char)(v & 0xFFu);
    p[1] = (unsigned char)((v >> 8) & 0xFFu);
    p[2] = (unsigned char)((v >> 16) & 0xFFu);
    p[3] = (unsigned char)((v >> 24) & 0xFFu);
}

static inline uint32_t wex_rg_fnv1a_(const unsigned char *data, size_t len) {
    uint32_t h = UINT32_C(2166136261);
    size_t i;
    for (i = 0; i < len; i++) {
        h ^= (uint32_t)data[i];
        h *= UINT32_C(16777619);
    }
    return h;
}

static inline size_t wex_rg_align16_(size_t n) {
    return (n + 15u) & ~(size_t)15u;
}

/* ---- Lifecycle ---- */

static inline void wex_rg_begin_token(WexRouteGraph *rg) {
    uint32_t i;
    if (!rg) return;
    rg->last_layer = UINT32_MAX;
    rg->hist_cursor = 0u;
    for (i = 0; i < WEX_RG_MAX_HOPS; i++) {
        rg->hist[i].valid = 0u;
        rg->hist[i].layer = 0u;
        rg->hist[i].k = 0u;
    }
}

static inline void wex_rg_reset(WexRouteGraph *rg) {
    size_t i, s, total_trans, total_coact;
    if (!rg || !rg->arena) return;
    total_trans = (size_t)rg->num_nodes * WEX_RG_MAX_HOPS;
    total_coact = (size_t)rg->num_nodes;
    for (i = 0; i < total_trans; i++) {
        for (s = 0; s < WEX_RG_TRANS_SLOTS; s++) {
            rg->trans[i].expert[s] = WEX_RG_EMPTY_EXPERT;
            rg->trans[i].weight[s] = 0u;
        }
    }
    memset(rg->trans_obs, 0, total_trans * sizeof(uint16_t));
    for (i = 0; i < total_coact; i++) {
        for (s = 0; s < WEX_RG_COACT_SLOTS; s++) {
            rg->coact[i].expert[s] = WEX_RG_EMPTY_EXPERT;
            rg->coact[i].weight[s] = 0u;
        }
    }
    memset(rg->comm_id, 0, (size_t)rg->num_nodes * sizeof(uint16_t));
    memset(rg->bridge_q8, 0, (size_t)rg->num_nodes * sizeof(uint16_t));
    memset(rg->god_score, 0, (size_t)rg->num_nodes * sizeof(uint32_t));
    memset(rg->node_hits, 0, (size_t)rg->num_nodes * sizeof(uint32_t));
    memset(rg->pinned, 0, (size_t)rg->num_nodes * sizeof(uint8_t));
    memset(rg->comm_window, 0, sizeof(rg->comm_window));
    rg->num_comms = 1u;
    rg->active_comm = 0u;
    rg->wave_counter = 0u;
    wex_rg_begin_token(rg);
}

static inline void wex_rg_free(WexRouteGraph *rg) {
    if (!rg) return;
    free(rg->arena);
    memset(rg, 0, sizeof(*rg));
}

static inline int wex_rg_init(WexRouteGraph *rg, uint32_t num_layers, uint32_t num_experts) {
    uint64_t n64;
    size_t off = 0u, sz_trans, sz_obs, sz_coact, sz_comm, sz_bridge, sz_god, sz_hits, sz_pin;
    size_t sz_lbl, sz_deg, sz_vol, sz_roff, sz_rcur, sz_redge;
    unsigned char *base;

    if (!rg || num_layers == 0u || num_experts == 0u ||
        num_layers > 65535u || num_experts > 65535u) {
        return WEX_RG_E_ARG;
    }
    n64 = (uint64_t)num_layers * (uint64_t)num_experts;
    if (n64 == 0u || n64 > WEX_RG_MAX_NODES) return WEX_RG_E_ARG;

    memset(rg, 0, sizeof(*rg));
    rg->num_layers = num_layers;
    rg->num_experts = num_experts;
    rg->num_nodes = (uint32_t)n64;

    sz_trans  = wex_rg_align16_((size_t)rg->num_nodes * WEX_RG_MAX_HOPS * sizeof(WexRgAdj8));
    sz_obs    = wex_rg_align16_((size_t)rg->num_nodes * WEX_RG_MAX_HOPS * sizeof(uint16_t));
    sz_coact  = wex_rg_align16_((size_t)rg->num_nodes * sizeof(WexRgAdj8));
    sz_comm   = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint16_t));
    sz_bridge = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint16_t));
    sz_god    = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint32_t));
    sz_hits   = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint32_t));
    sz_pin    = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint8_t));
    sz_lbl    = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint32_t));
    sz_deg    = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint32_t));
    sz_vol    = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint64_t));
    sz_roff   = wex_rg_align16_(((size_t)rg->num_nodes + 1u) * sizeof(uint32_t));
    sz_rcur   = wex_rg_align16_((size_t)rg->num_nodes * sizeof(uint32_t));
    sz_redge  = wex_rg_align16_((size_t)rg->num_nodes * WEX_RG_TRANS_SLOTS * sizeof(WexRgEdge));

    off = sz_trans + sz_obs + sz_coact + sz_comm + sz_bridge + sz_god + sz_hits + sz_pin +
          sz_lbl + sz_deg + sz_vol + sz_roff + sz_rcur + sz_redge;
    base = (unsigned char *)malloc(off);
    if (!base) {
        memset(rg, 0, sizeof(*rg));
        return WEX_RG_E_OOM;
    }
    rg->arena = base;
    off = 0u;
    rg->trans             = (WexRgAdj8 *)(void *)(base + off); off += sz_trans;
    rg->trans_obs         = (uint16_t *)(void *)(base + off);  off += sz_obs;
    rg->coact             = (WexRgAdj8 *)(void *)(base + off); off += sz_coact;
    rg->comm_id           = (uint16_t *)(void *)(base + off);  off += sz_comm;
    rg->bridge_q8         = (uint16_t *)(void *)(base + off);  off += sz_bridge;
    rg->god_score         = (uint32_t *)(void *)(base + off);  off += sz_god;
    rg->node_hits         = (uint32_t *)(void *)(base + off);  off += sz_hits;
    rg->pinned            = (uint8_t *)(void *)(base + off);   off += sz_pin;
    rg->scratch_label     = (uint32_t *)(void *)(base + off);  off += sz_lbl;
    rg->scratch_deg       = (uint32_t *)(void *)(base + off);  off += sz_deg;
    rg->scratch_vol       = (uint64_t *)(void *)(base + off);  off += sz_vol;
    rg->scratch_rev_off   = (uint32_t *)(void *)(base + off);  off += sz_roff;
    rg->scratch_rev_cur   = (uint32_t *)(void *)(base + off);  off += sz_rcur;
    rg->scratch_rev_edges = (WexRgEdge *)(void *)(base + off);

    wex_rg_reset(rg);
    return WEX_RG_OK;
}

/* ---- Fixed-slot top-K edge insertion with integer decay (SoA 8-slot block) ---- */

static inline void wex_rg_decay_adj_(WexRgAdj8 *adj) {
    uint32_t i, w = 0u;
    for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
        uint16_t ex = adj->expert[i];
        uint16_t nw;
        if (ex == WEX_RG_EMPTY_EXPERT) break;
        nw = (uint16_t)(adj->weight[i] >> 1);
        if (nw > 0u) {
            adj->expert[w] = ex;
            adj->weight[w] = nw;
            w++;
        }
    }
    for (; w < WEX_RG_TRANS_SLOTS; w++) {
        adj->expert[w] = WEX_RG_EMPTY_EXPERT;
        adj->weight[w] = 0u;
    }
}

static inline void wex_rg_adj_bump_(WexRgAdj8 *adj, uint16_t dst, uint32_t decay_thresh) {
    uint32_t i;
    for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
        uint16_t ex = adj->expert[i];
        if (ex == dst) {
            uint16_t nw = (uint16_t)(adj->weight[i] + 1u);
            adj->weight[i] = nw;
            if (i > 0u && nw > adj->weight[i - 1u]) {
                uint16_t te = adj->expert[i - 1u];
                uint16_t tw = adj->weight[i - 1u];
                adj->expert[i - 1u] = dst;
                adj->weight[i - 1u] = nw;
                adj->expert[i] = te;
                adj->weight[i] = tw;
            }
            if (decay_thresh && adj->weight[0] >= decay_thresh) {
                wex_rg_decay_adj_(adj);
            }
            return;
        }
        if (ex == WEX_RG_EMPTY_EXPERT) {
            adj->expert[i] = dst;
            adj->weight[i] = 1u;
            return;
        }
    }
    if (adj->weight[WEX_RG_TRANS_SLOTS - 1u] <= 1u) {
        adj->expert[WEX_RG_TRANS_SLOTS - 1u] = dst;
        adj->weight[WEX_RG_TRANS_SLOTS - 1u] = 1u;
    } else {
        adj->weight[WEX_RG_TRANS_SLOTS - 1u]--;
    }
}

/* ---- #1 Online Wave Observation (< 1 us per wave, zero malloc) ---- */

static inline void wex_rg_observe_wave(WexRouteGraph *rg, uint32_t layer,
                                       const uint32_t *experts, uint32_t k) {
    uint32_t i, j, s, kk = 0u;
    uint16_t clean[WEX_RG_MAX_TOPK];

    if (!rg || !rg->arena || !experts || layer >= rg->num_layers || k == 0u) return;

    /* Sanitize & deduplicate experts in this wave */
    for (i = 0; i < k && kk < WEX_RG_MAX_TOPK; i++) {
        uint32_t e = experts[i];
        uint32_t dup = 0u;
        if (e >= rg->num_experts) continue;
        for (j = 0; j < kk; j++) {
            if (clean[j] == (uint16_t)e) { dup = 1u; break; }
        }
        if (!dup) clean[kk++] = (uint16_t)e;
    }
    if (kk == 0u) return;

    /* Detect start of a new token pass */
    if (rg->last_layer != UINT32_MAX && layer <= rg->last_layer) {
        for (s = 0; s < WEX_RG_MAX_HOPS; s++) rg->hist[s].valid = 0u;
    }

    /* 1. Multi-hop transitions from previous layers in this token (h = 1..3) */
    for (s = 0; s < WEX_RG_MAX_HOPS; s++) {
        const WexRgWaveHist *hprev = &rg->hist[s];
        uint32_t hop, hop_idx;
        if (!hprev->valid || layer <= hprev->layer) continue;
        hop = layer - hprev->layer;
        if (hop == 0u || hop > WEX_RG_MAX_HOPS) continue;
        hop_idx = hop - 1u;

        for (i = 0; i < hprev->k; i++) {
            uint32_t src_node = hprev->layer * rg->num_experts + hprev->experts[i];
            size_t obs_idx = (size_t)src_node * WEX_RG_MAX_HOPS + hop_idx;
            WexRgAdj8 *adj = &rg->trans[obs_idx];
            uint16_t obs = (uint16_t)(rg->trans_obs[obs_idx] + 1u);

            if (obs >= WEX_RG_DECAY_THRESH) {
                wex_rg_decay_adj_(adj);
                obs = (uint16_t)(obs >> 1);
                if (obs == 0u) obs = 1u;
            }
            rg->trans_obs[obs_idx] = obs;

            for (j = 0; j < kk; j++) {
                wex_rg_adj_bump_(adj, clean[j], 0u);
            }
            if (adj->weight[0] > obs) adj->weight[0] = obs;
        }
    }

    /* 2. Intra-layer co-activations + hit counts + active community window */
    rg->wave_counter++;
    if ((rg->wave_counter & 7u) == 0u) {
        uint32_t c;
        for (c = 0; c < rg->num_comms && c < WEX_RG_MAX_COMMS; c++) {
            rg->comm_window[c] >>= 1;
        }
    }

    {
        uint32_t base = layer * rg->num_experts;
        for (i = 0; i < kk; i++) {
            uint32_t rec = base + clean[i];
            uint32_t c = rg->comm_id[rec];
            WexRgAdj8 *co_i = &rg->coact[rec];

            rg->node_hits[rec]++;
            if (c < WEX_RG_MAX_COMMS) {
                /* Down-weight cross-domain god nodes so domain shifts snap immediately */
                uint32_t bq = rg->bridge_q8[rec];
                uint32_t vote = (rg->pinned[rec] || bq >= 128u) ? 2u : (bq >= 64u ? 8u : 16u);
                rg->comm_window[c] += vote;
            }
            for (j = i + 1u; j < kk; j++) {
                uint32_t rec_j = base + clean[j];
                wex_rg_adj_bump_(co_i, clean[j], WEX_RG_COACT_THRESH);
                wex_rg_adj_bump_(&rg->coact[rec_j], clean[i], WEX_RG_COACT_THRESH);
            }
        }
    }

    /* Update dominant active community */
    {
        uint32_t c, best_c = rg->active_comm, best_v = 0u;
        uint32_t nc = rg->num_comms < WEX_RG_MAX_COMMS ? rg->num_comms : WEX_RG_MAX_COMMS;
        for (c = 0; c < nc; c++) {
            if (rg->comm_window[c] > best_v) {
                best_v = rg->comm_window[c];
                best_c = c;
            }
        }
        if (best_v > 0u) rg->active_comm = best_c;
    }

    /* 3. Push current wave into circular history */
    {
        WexRgWaveHist *slot = &rg->hist[rg->hist_cursor];
        slot->layer = layer;
        slot->k = kk;
        memcpy(slot->experts, clean, (size_t)kk * sizeof(uint16_t));
        slot->valid = 1u;
        rg->hist_cursor = (rg->hist_cursor + 1u) % WEX_RG_MAX_HOPS;
        rg->last_layer = layer;
    }
}

/* ---- #1 Multi-Hop Prefetch Predictor (O(1) stack-only, zero malloc) ---- */

static inline uint32_t wex_rg_predict_prefetch(const WexRouteGraph *rg, uint32_t layer,
                                               const uint32_t *experts, uint32_t k,
                                               uint32_t horizon, uint32_t min_conf_q8,
                                               uint32_t *out_recs, uint32_t max_out) {
    /* 512-slot stack table (<25% load factor -> ~1 probe/lookup, single vectorized memset) */
    uint32_t ht_key[512];
    uint32_t ht_sum[512];
    uint16_t ht_max[512];
    uint8_t  ht_hop[512];
    uint16_t used[512];
    uint32_t n_used = 0u;

    uint32_t h, i, s, kk, out_n = 0u;
    uint32_t top_rec[64];
    uint32_t top_score[64];
    uint32_t cap;

    if (!rg || !rg->arena || !experts || !out_recs || max_out == 0u ||
        k == 0u || layer >= rg->num_layers) {
        return 0u;
    }
    if (horizon == 0u) return 0u;
    if (horizon > WEX_RG_MAX_HOPS) horizon = WEX_RG_MAX_HOPS;
    kk = k < WEX_RG_MAX_TOPK ? k : WEX_RG_MAX_TOPK;

    memset(ht_key, 0xFF, sizeof(ht_key));

    for (h = 1u; h <= horizon; h++) {
        uint32_t dst_layer = layer + h;
        uint32_t dst_base;
        if (dst_layer >= rg->num_layers) break;
        dst_base = dst_layer * rg->num_experts;

        for (i = 0; i < kk; i++) {
            uint32_t e = experts[i];
            uint32_t src_node;
            size_t obs_idx;
            uint32_t obs, inv_obs_q16;
            const WexRgAdj8 *adj;
            if (e >= rg->num_experts) continue;

            src_node = layer * rg->num_experts + e;
            obs_idx = (size_t)src_node * WEX_RG_MAX_HOPS + (h - 1u);
            obs = rg->trans_obs[obs_idx];
            if (obs == 0u) continue;
            inv_obs_q16 = (256u << 16) / obs;
            adj = &rg->trans[obs_idx];

            for (s = 0; s < WEX_RG_TRANS_SLOTS; s++) {
                uint16_t dst_e = adj->expert[s];
                uint32_t w, conf_q8, rec, slot_i;
                if (dst_e == WEX_RG_EMPTY_EXPERT) break;
                w = adj->weight[s];
                if (w == 0u) continue;
                conf_q8 = (w * inv_obs_q16 + 0x8000u) >> 16;
                if (conf_q8 == 0u) continue;
                if (conf_q8 > 256u) conf_q8 = 256u;

                rec = dst_base + (uint32_t)dst_e;
                slot_i = ((rec * UINT32_C(2654435761)) >> 23) & 511u;
                for (;;) {
                    if (ht_key[slot_i] == rec) {
                        ht_sum[slot_i] += conf_q8;
                        if (conf_q8 > ht_max[slot_i]) ht_max[slot_i] = (uint16_t)conf_q8;
                        break;
                    }
                    if (ht_key[slot_i] == UINT32_MAX) {
                        if (n_used < 511u) {
                            ht_key[slot_i] = rec;
                            ht_sum[slot_i] = conf_q8;
                            ht_max[slot_i] = (uint16_t)conf_q8;
                            ht_hop[slot_i] = (uint8_t)h;
                            used[n_used++] = (uint16_t)slot_i;
                        }
                        break;
                    }
                    slot_i = (slot_i + 1u) & 511u;
                }
            }
        }
    }

    if (n_used == 0u) return 0u;

    /* Rank candidates (urgency-weighted aggregated confidence, deduplicated) */
    cap = max_out < 64u ? max_out : 64u;
    for (i = 0; i < n_used; i++) {
        uint32_t idx = used[i];
        uint32_t rec = ht_key[idx];
        uint32_t sum_q8 = ht_sum[idx];
        uint32_t max_q8 = ht_max[idx];
        uint32_t hop = ht_hop[idx];
        uint32_t score, pos;

        if (min_conf_q8 > 0u && max_q8 < min_conf_q8 && (sum_q8 / kk) < min_conf_q8) {
            continue;
        }
        /* Slight priority for nearer horizons (h=1: 4/4, h=2: 3/4, h=3: 2/4) */
        score = (sum_q8 * (5u - hop)) >> 2;
        if (score == 0u) score = 1u;

        if (out_n < cap) {
            pos = out_n++;
        } else if (score > top_score[cap - 1u] ||
                   (score == top_score[cap - 1u] && rec < top_rec[cap - 1u])) {
            pos = cap - 1u;
        } else {
            continue;
        }
        top_rec[pos] = rec;
        top_score[pos] = score;
        while (pos > 0u && (top_score[pos] > top_score[pos - 1u] ||
                            (top_score[pos] == top_score[pos - 1u] && top_rec[pos] < top_rec[pos - 1u]))) {
            uint32_t tr = top_rec[pos - 1u];
            uint32_t ts = top_score[pos - 1u];
            top_rec[pos - 1u] = top_rec[pos];
            top_score[pos - 1u] = top_score[pos];
            top_rec[pos] = tr;
            top_score[pos] = ts;
            pos--;
        }
    }

    for (i = 0; i < out_n; i++) out_recs[i] = top_rec[i];
    return out_n;
}

/* ---- #2 Community Detection + God-Node Centrality (zero malloc) ---- */

static inline uint32_t wex_rg_aff_w_(uint32_t raw_w, uint32_t hu, uint32_t hv, uint64_t mean_hits) {
    uint64_t denom = (uint64_t)hu + (uint64_t)hv;
    uint64_t val;
    if (raw_w == 0u) return 0u;
    if (denom == 0u || mean_hits == 0u) return raw_w;
    val = ((uint64_t)raw_w * 256u * mean_hits) / denom;
    if (val == 0u) val = 1u;
    if (val > 65535u) val = 65535u;
    return (uint32_t)val;
}

static inline void wex_rg_rebuild_communities(WexRouteGraph *rg, uint32_t max_iters) {
    uint32_t u, i, iter, n;
    uint64_t total_vol = 0u, sum_hits = 0u, active_nodes = 0u, mean_hits = 1u;
    uint32_t *lbl, *deg, *rev_off, *rev_cur;
    uint64_t *vol;
    WexRgEdge *rev_edges;

    if (!rg || !rg->arena || rg->num_nodes == 0u) return;
    if (max_iters == 0u) max_iters = 16u;

    n = rg->num_nodes;
    lbl = rg->scratch_label;
    deg = rg->scratch_deg;
    vol = rg->scratch_vol;
    rev_off = rg->scratch_rev_off;
    rev_cur = rg->scratch_rev_cur;
    rev_edges = rg->scratch_rev_edges;

    for (u = 0; u < n; u++) {
        if (rg->node_hits[u] > 0u) {
            sum_hits += rg->node_hits[u];
            active_nodes++;
        }
    }
    if (active_nodes > 0u) {
        mean_hits = sum_hits / active_nodes;
        if (mean_hits == 0u) mean_hits = 1u;
    }

    /* 1. Build reverse hop-1 CSR so inter-layer transitions are undirected for clustering */
    memset(rev_off, 0, ((size_t)n + 1u) * sizeof(uint32_t));
    for (u = 0; u < n; u++) {
        uint32_t L = u / rg->num_experts;
        const WexRgAdj8 *ts;
        if (L + 1u >= rg->num_layers) continue;
        ts = &rg->trans[(size_t)u * WEX_RG_MAX_HOPS];
        for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
            if (ts->expert[i] == WEX_RG_EMPTY_EXPERT) break;
            if (ts->weight[i] == 0u || ts->expert[i] >= rg->num_experts) continue;
            rev_off[(L + 1u) * rg->num_experts + ts->expert[i] + 1u]++;
        }
    }
    for (u = 1u; u <= n; u++) rev_off[u] += rev_off[u - 1u];
    memcpy(rev_cur, rev_off, (size_t)n * sizeof(uint32_t));
    for (u = 0; u < n; u++) {
        uint32_t L = u / rg->num_experts;
        uint16_t src_e = (uint16_t)(u % rg->num_experts);
        const WexRgAdj8 *ts;
        if (L + 1u >= rg->num_layers) continue;
        ts = &rg->trans[(size_t)u * WEX_RG_MAX_HOPS];
        for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
            uint32_t dst_u, pos;
            if (ts->expert[i] == WEX_RG_EMPTY_EXPERT) break;
            if (ts->weight[i] == 0u || ts->expert[i] >= rg->num_experts) continue;
            dst_u = (L + 1u) * rg->num_experts + ts->expert[i];
            pos = rev_cur[dst_u]++;
            rev_edges[pos].expert = src_e;
            rev_edges[pos].weight = ts->weight[i];
        }
    }

    /* 2. Compute scale-invariant hit-normalized weighted degrees & init singleton labels */
    for (u = 0; u < n; u++) {
        uint32_t L = u / rg->num_experts;
        uint32_t hu = rg->node_hits[u];
        uint32_t d = 0u, h;
        {
            uint32_t base = L * rg->num_experts;
            const WexRgAdj8 *co = &rg->coact[u];
            for (i = 0; i < WEX_RG_COACT_SLOTS; i++) {
                if (co->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                if (co->expert[i] >= rg->num_experts) continue;
                d += wex_rg_aff_w_(co->weight[i], hu, rg->node_hits[base + co->expert[i]], mean_hits);
            }
        }
        for (h = 1u; h <= WEX_RG_MAX_HOPS && L + h < rg->num_layers; h++) {
            uint32_t next_base = (L + h) * rg->num_experts;
            const WexRgAdj8 *ts = &rg->trans[(size_t)u * WEX_RG_MAX_HOPS + (h - 1u)];
            for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
                if (ts->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                if (ts->expert[i] >= rg->num_experts) continue;
                d += wex_rg_aff_w_(ts->weight[i], hu, rg->node_hits[next_base + ts->expert[i]], mean_hits);
            }
        }
        if (L > 0u) {
            uint32_t prev_base = (L - 1u) * rg->num_experts;
            uint32_t end_r = rev_off[u + 1u];
            for (i = rev_off[u]; i < end_r; i++) {
                d += wex_rg_aff_w_(rev_edges[i].weight, hu, rg->node_hits[prev_base + rev_edges[i].expert], mean_hits);
            }
        }
        deg[u] = d;
        lbl[u] = u;
        vol[u] = d;
        total_vol += d;
    }

    if (total_vol == 0u) {
        memset(rg->comm_id, 0, (size_t)n * sizeof(uint16_t));
        memset(rg->bridge_q8, 0, (size_t)n * sizeof(uint16_t));
        for (u = 0; u < n; u++) rg->god_score[u] = rg->node_hits[u];
        rg->num_comms = 1u;
        rg->active_comm = 0u;
        return;
    }

    /* 3. Phase-1 Louvain modularity-regularized local moves (normalized affinity) */
    for (iter = 0; iter < max_iters; iter++) {
        uint32_t changed = 0u;
        uint32_t step_idx;
        for (step_idx = 0; step_idx < n; step_idx++) {
            uint32_t cur = (iter & 1u) ? (n - 1u - step_idx) : step_idx;
            uint32_t L = cur / rg->num_experts;
            uint32_t hu = rg->node_hits[cur];
            uint32_t k_u = deg[cur];
            uint32_t old_c = lbl[cur];
            uint32_t cand_c[64];
            uint32_t cand_w[64];
            uint32_t nc = 0u, h;
            uint32_t best_c = old_c;
            int64_t  best_gain;

            if (k_u == 0u) continue;

#define WEX_RG_ACC_NBR_(NBR_NODE, WEIGHT_VAL)                                          \
            do {                                                                       \
                uint32_t nc_lbl = lbl[(NBR_NODE)];                                     \
                uint32_t ci_;                                                          \
                for (ci_ = 0; ci_ < nc; ci_++) {                                       \
                    if (cand_c[ci_] == nc_lbl) { cand_w[ci_] += (WEIGHT_VAL); break; } \
                }                                                                      \
                if (ci_ == nc && nc < 64u) {                                           \
                    cand_c[nc] = nc_lbl;                                               \
                    cand_w[nc] = (WEIGHT_VAL);                                         \
                    nc++;                                                              \
                }                                                                      \
            } while (0)

            {
                uint32_t base = L * rg->num_experts;
                const WexRgAdj8 *co = &rg->coact[cur];
                for (i = 0; i < WEX_RG_COACT_SLOTS; i++) {
                    if (co->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                    if (co->weight[i] == 0u || co->expert[i] >= rg->num_experts) continue;
                    uint32_t nb = base + co->expert[i];
                    WEX_RG_ACC_NBR_(nb, wex_rg_aff_w_(co->weight[i], hu, rg->node_hits[nb], mean_hits));
                }
            }
            for (h = 1u; h <= WEX_RG_MAX_HOPS && L + h < rg->num_layers; h++) {
                uint32_t next_base = (L + h) * rg->num_experts;
                const WexRgAdj8 *ts = &rg->trans[(size_t)cur * WEX_RG_MAX_HOPS + (h - 1u)];
                for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
                    if (ts->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                    if (ts->weight[i] == 0u || ts->expert[i] >= rg->num_experts) continue;
                    uint32_t nb = next_base + ts->expert[i];
                    WEX_RG_ACC_NBR_(nb, wex_rg_aff_w_(ts->weight[i], hu, rg->node_hits[nb], mean_hits));
                }
            }
            if (L > 0u) {
                uint32_t prev_base = (L - 1u) * rg->num_experts;
                uint32_t end_r = rev_off[cur + 1u];
                for (i = rev_off[cur]; i < end_r; i++) {
                    uint32_t nb = prev_base + rev_edges[i].expert;
                    WEX_RG_ACC_NBR_(nb, wex_rg_aff_w_(rev_edges[i].weight, hu, rg->node_hits[nb], mean_hits));
                }
            }
#undef WEX_RG_ACC_NBR_

            if (nc == 0u) continue;

            vol[old_c] -= k_u;
            best_gain = -((int64_t)k_u * (int64_t)vol[old_c]);
            for (i = 0; i < nc; i++) {
                uint32_t cc = cand_c[i];
                int64_t gain = (int64_t)cand_w[i] * (int64_t)total_vol -
                               (int64_t)k_u * (int64_t)vol[cc];
                if (gain > best_gain || (gain == best_gain && cc < best_c)) {
                    best_gain = gain;
                    best_c = cc;
                }
            }
            vol[best_c] += k_u;
            if (best_c != old_c) {
                lbl[cur] = best_c;
                changed++;
            }
        }
        if (changed == 0u) break;
    }

    /* 4. Phase-2 Louvain community-level modularity merge (joins fragmented layers) */
    {
        uint32_t top_lbl[WEX_RG_MAX_COMMS];
        uint64_t top_vol[WEX_RG_MAX_COMMS];
        uint32_t ntop = 0u;
        uint32_t c, c2;

        for (u = 0; u < n; u++) {
            uint64_t v = vol[u];
            uint32_t pos;
            if (v == 0u) continue;
            if (ntop < WEX_RG_MAX_COMMS) {
                pos = ntop++;
            } else if (v > top_vol[WEX_RG_MAX_COMMS - 1u]) {
                pos = WEX_RG_MAX_COMMS - 1u;
            } else {
                continue;
            }
            top_lbl[pos] = u;
            top_vol[pos] = v;
            while (pos > 0u && top_vol[pos] > top_vol[pos - 1u]) {
                uint32_t tl = top_lbl[pos - 1u];
                uint64_t tv = top_vol[pos - 1u];
                top_lbl[pos - 1u] = top_lbl[pos];
                top_vol[pos - 1u] = top_vol[pos];
                top_lbl[pos] = tl;
                top_vol[pos] = tv;
                pos--;
            }
        }

        if (ntop == 0u) {
            memset(rg->comm_id, 0, (size_t)n * sizeof(uint16_t));
            rg->num_comms = 1u;
        } else {
            uint64_t c_edge[WEX_RG_MAX_COMMS][WEX_RG_MAX_COMMS];
            uint64_t c_vol[WEX_RG_MAX_COMMS];
            uint32_t c_map[WEX_RG_MAX_COMMS];
            uint32_t active_c = ntop;

            for (u = 0; u < n; u++) rev_cur[u] = UINT32_MAX;
            for (i = 0; i < ntop; i++) {
                rev_cur[top_lbl[i]] = i;
                c_vol[i] = 0u;
                c_map[i] = i;
            }
            for (u = 0; u < n; u++) {
                uint32_t cid = rev_cur[lbl[u]];
                if (cid == UINT32_MAX) cid = ntop - 1u;
                rg->comm_id[u] = (uint16_t)cid;
                c_vol[cid] += deg[u];
            }

            /* Accumulate directed community-to-community normalized edge weight */
            memset(c_edge, 0, sizeof(c_edge));
            for (u = 0; u < n; u++) {
                uint32_t L = u / rg->num_experts;
                uint32_t hu = rg->node_hits[u];
                uint32_t cu = rg->comm_id[u];
                uint32_t h;
                {
                    uint32_t base = L * rg->num_experts;
                    const WexRgAdj8 *co = &rg->coact[u];
                    for (i = 0; i < WEX_RG_COACT_SLOTS; i++) {
                        if (co->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                        if (co->weight[i] == 0u || co->expert[i] >= rg->num_experts) continue;
                        uint32_t nb = base + co->expert[i];
                        c_edge[cu][rg->comm_id[nb]] +=
                            wex_rg_aff_w_(co->weight[i], hu, rg->node_hits[nb], mean_hits);
                    }
                }
                for (h = 1u; h <= WEX_RG_MAX_HOPS && L + h < rg->num_layers; h++) {
                    uint32_t next_base = (L + h) * rg->num_experts;
                    const WexRgAdj8 *ts = &rg->trans[(size_t)u * WEX_RG_MAX_HOPS + (h - 1u)];
                    for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
                        if (ts->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                        if (ts->weight[i] == 0u || ts->expert[i] >= rg->num_experts) continue;
                        uint32_t nb = next_base + ts->expert[i];
                        c_edge[cu][rg->comm_id[nb]] +=
                            wex_rg_aff_w_(ts->weight[i], hu, rg->node_hits[nb], mean_hits);
                    }
                }
                if (L > 0u) {
                    uint32_t prev_base = (L - 1u) * rg->num_experts;
                    uint32_t end_r = rev_off[u + 1u];
                    for (i = rev_off[u]; i < end_r; i++) {
                        uint32_t nb = prev_base + rev_edges[i].expert;
                        c_edge[cu][rg->comm_id[nb]] +=
                            wex_rg_aff_w_(rev_edges[i].weight, hu, rg->node_hits[nb], mean_hits);
                    }
                }
            }

            /* Greedily merge community pairs with strictly positive modularity delta (gamma=0.5 for deep MoEs) */
            for (;;) {
                int64_t best_dq = 0;
                uint32_t best_a = 0u, best_b = 0u;
                for (c = 0; c < ntop; c++) {
                    if (c_vol[c] == 0u) continue;
                    for (c2 = c + 1u; c2 < ntop; c2++) {
                        uint64_t w_both;
                        int64_t dq;
                        if (c_vol[c2] == 0u) continue;
                        w_both = c_edge[c][c2] + c_edge[c2][c];
                        if (w_both == 0u) continue;
                        dq = (int64_t)(w_both * (total_vol >> 8)) -
                             (int64_t)((c_vol[c] >> 4) * (c_vol[c2] >> 4));
                        if (dq > best_dq) {
                            best_dq = dq;
                            best_a = c;
                            best_b = c2;
                        }
                    }
                }
                if (best_dq <= 0) break;
                c_vol[best_a] += c_vol[best_b];
                c_vol[best_b] = 0u;
                for (c = 0; c < ntop; c++) {
                    c_edge[best_a][c] += c_edge[best_b][c];
                    c_edge[c][best_a] += c_edge[c][best_b];
                    c_edge[best_b][c] = 0u;
                    c_edge[c][best_b] = 0u;
                }
                for (c = 0; c < ntop; c++) {
                    if (c_map[c] == best_b) c_map[c] = best_a;
                }
                active_c--;
            }

            /* Re-compact surviving community IDs into 0..num_comms-1 sorted by volume */
            {
                uint32_t final_id[WEX_RG_MAX_COMMS];
                uint32_t nf = 0u;
                for (c = 0; c < ntop; c++) final_id[c] = UINT32_MAX;
                for (c = 0; c < ntop; c++) {
                    if (c_vol[c] > 0u) final_id[c] = nf++;
                }
                if (nf == 0u) nf = 1u;
                for (u = 0; u < n; u++) {
                    uint32_t root = c_map[rg->comm_id[u]];
                    uint32_t fid = final_id[root];
                    rg->comm_id[u] = (uint16_t)(fid < nf ? fid : 0u);
                }
                rg->num_comms = nf;
                (void)active_c;
            }
        }
        if (rg->active_comm >= rg->num_comms) rg->active_comm = 0u;
    }

    /* 5. Compute cross-community participation coefficient (bridge_q8) & god_score */
    for (u = 0; u < n; u++) {
        uint32_t L = u / rg->num_experts;
        uint32_t cw[WEX_RG_MAX_COMMS];
        uint32_t w_tot = 0u, raw_w_sum = 0u, c, h, part_q8 = 0u;
        uint64_t sum_sq_q16 = 0u;
        uint32_t nc = rg->num_comms < WEX_RG_MAX_COMMS ? rg->num_comms : WEX_RG_MAX_COMMS;
        memset(cw, 0, (size_t)nc * sizeof(uint32_t));

        /* Use damped edge weight (capped per neighbor) so one peer hub cannot hide cross-community bridges */
        {
            uint32_t base = L * rg->num_experts;
            const WexRgAdj8 *co = &rg->coact[u];
            for (i = 0; i < WEX_RG_COACT_SLOTS; i++) {
                uint32_t ew;
                if (co->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                if (co->weight[i] == 0u || co->expert[i] >= rg->num_experts) continue;
                raw_w_sum += co->weight[i];
                ew = co->weight[i] > 32u ? 32u : co->weight[i];
                c = rg->comm_id[base + co->expert[i]];
                if (c < nc) cw[c] += ew;
                w_tot += ew;
            }
        }
        for (h = 1u; h <= WEX_RG_MAX_HOPS && L + h < rg->num_layers; h++) {
            uint32_t next_base = (L + h) * rg->num_experts;
            const WexRgAdj8 *ts = &rg->trans[(size_t)u * WEX_RG_MAX_HOPS + (h - 1u)];
            for (i = 0; i < WEX_RG_TRANS_SLOTS; i++) {
                uint32_t ew;
                if (ts->expert[i] == WEX_RG_EMPTY_EXPERT) break;
                if (ts->weight[i] == 0u || ts->expert[i] >= rg->num_experts) continue;
                raw_w_sum += ts->weight[i];
                ew = ts->weight[i] > 32u ? 32u : ts->weight[i];
                c = rg->comm_id[next_base + ts->expert[i]];
                if (c < nc) cw[c] += ew;
                w_tot += ew;
            }
        }
        if (L > 0u) {
            uint32_t prev_base = (L - 1u) * rg->num_experts;
            uint32_t end_r = rev_off[u + 1u];
            for (i = rev_off[u]; i < end_r; i++) {
                uint32_t ew = rev_edges[i].weight > 32u ? 32u : rev_edges[i].weight;
                raw_w_sum += rev_edges[i].weight;
                c = rg->comm_id[prev_base + rev_edges[i].expert];
                if (c < nc) cw[c] += ew;
                w_tot += ew;
            }
        }

        if (w_tot > 0u && nc > 1u) {
            for (c = 0; c < nc; c++) {
                if (cw[c] == 0u) continue;
                uint64_t frac_q8 = ((uint64_t)cw[c] * 256u) / w_tot;
                sum_sq_q16 += frac_q8 * frac_q8;
            }
            part_q8 = (sum_sq_q16 < 65536u) ? (uint32_t)(256u - (sum_sq_q16 >> 8)) : 0u;
        }
        rg->bridge_q8[u] = (uint16_t)part_q8;
        {
            /* Combine activation frequency + raw degree mass with bridge participation bonus (1x..3x) */
            uint64_t mass = (uint64_t)rg->node_hits[u] * 4u + ((uint64_t)raw_w_sum >> 4);
            uint64_t mult = 128u + (uint64_t)part_q8;
            uint64_t score = (mass * mult) >> 7;
            rg->god_score[u] = score > UINT32_MAX ? UINT32_MAX : (uint32_t)score;
        }
    }
}

/* ---- #2 God-Node Selection, Pinning, Active Community & Eviction ---- */

static inline uint32_t wex_rg_top_god_nodes(const WexRouteGraph *rg,
                                            uint32_t *out_recs, uint32_t max_pin) {
    uint32_t u, out_n = 0u;
    if (!rg || !rg->arena || !out_recs || max_pin == 0u) return 0u;

    /* Partial insertion into out_recs sorted by (god_score desc, rec asc); zero malloc */
    for (u = 0; u < rg->num_nodes; u++) {
        uint32_t sc = rg->god_score[u];
        uint32_t pos;
        if (sc == 0u) continue;
        if (out_n < max_pin) {
            pos = out_n++;
        } else {
            uint32_t tail_sc = rg->god_score[out_recs[max_pin - 1u]];
            if (sc < tail_sc || (sc == tail_sc && u >= out_recs[max_pin - 1u])) continue;
            pos = max_pin - 1u;
        }
        out_recs[pos] = u;
        while (pos > 0u) {
            uint32_t prev = out_recs[pos - 1u];
            uint32_t prev_sc = rg->god_score[prev];
            if (sc > prev_sc || (sc == prev_sc && u < prev)) {
                out_recs[pos - 1u] = u;
                out_recs[pos] = prev;
                pos--;
            } else {
                break;
            }
        }
    }
    return out_n;
}

static inline void wex_rg_set_pinned(WexRouteGraph *rg, const uint32_t *recs, uint32_t n) {
    uint32_t i;
    if (!rg || !rg->arena) return;
    memset(rg->pinned, 0, (size_t)rg->num_nodes * sizeof(uint8_t));
    if (!recs) return;
    for (i = 0; i < n; i++) {
        if (recs[i] < rg->num_nodes) rg->pinned[recs[i]] = 1u;
    }
}

static inline uint32_t wex_rg_active_community(const WexRouteGraph *rg) {
    if (!rg) return 0u;
    return rg->active_comm;
}

static inline int32_t wex_rg_evict_victim(const WexRouteGraph *rg,
                                          const uint32_t *resident_recs,
                                          const uint64_t *last_used,
                                          uint32_t n, uint64_t now) {
    uint32_t i;
    int32_t  best_idx = -1;
    uint32_t best_tier = 99u;
    uint64_t best_age = 0u;
    uint32_t best_god = UINT32_MAX;
    uint32_t active_c;
    int use_comm;

    if (!rg || !rg->arena || !resident_recs || !last_used || n == 0u) return -1;
    active_c = rg->active_comm;
    use_comm = (rg->num_comms > 1u);

    for (i = 0; i < n; i++) {
        uint32_t rec = resident_recs[i];
        uint64_t age = (now >= last_used[i]) ? (now - last_used[i]) : 0u;
        uint32_t tier, gsc;

        if (rec >= rg->num_nodes) {
            tier = 0u;
            gsc = 0u;
        } else if (rg->pinned[rec]) {
            tier = 4u; /* Pinned god node: never evict while unpinned slots exist */
            gsc = rg->god_score[rec];
        } else if (use_comm && rg->comm_id[rec] == active_c) {
            /* Active domain community: protect core experts, shed cold one-shot noise first */
            tier = (rg->node_hits[rec] <= 3u) ? 1u : 3u;
            gsc = rg->god_score[rec];
        } else {
            /* Out-of-domain: shed cold one-shot noise first (tier 1), then stale domains (tier 2) */
            tier = (rg->node_hits[rec] <= 3u) ? 1u : 2u;
            gsc = rg->god_score[rec];
        }

        if (best_idx < 0 ||
            tier < best_tier ||
            (tier == best_tier && age > best_age) ||
            (tier == best_tier && age == best_age && gsc < best_god)) {
            best_idx = (int32_t)i;
            best_tier = tier;
            best_age = age;
            best_god = gsc;
        }
    }
    return best_idx;
}

/* ---- Compact Binary Persistence ("WRG1" + FNV-1a checksum) ---- */

static inline uint64_t wex_rg_body_bytes_for_(uint32_t num_nodes) {
    /* comm_id(2) + god_score(4) + node_hits(4) + bridge_q8(2) + pinned(1) = 13 B/node
     * trans_obs: MAX_HOPS * 2 = 6 B/node
     * trans: MAX_HOPS * TRANS_SLOTS * 4 = 96 B/node
     * coact: COACT_SLOTS * 4 = 32 B/node
     * Total = 147 B/node */
    return (uint64_t)num_nodes * (13u + WEX_RG_MAX_HOPS * 2u +
                                  WEX_RG_MAX_HOPS * WEX_RG_TRANS_SLOTS * 4u +
                                  WEX_RG_COACT_SLOTS * 4u);
}

static inline size_t wex_rg_serialized_size(const WexRouteGraph *rg) {
    if (!rg || !rg->arena) return 0u;
    return (size_t)(WEX_RG_HEADER_BYTES + wex_rg_body_bytes_for_(rg->num_nodes) + 4u);
}

static inline int wex_rg_save_buf(const WexRouteGraph *rg, unsigned char *buf,
                                  size_t cap, size_t *written) {
    uint64_t body64;
    size_t total, at = 0u, i, nt, nc;
    uint32_t crc;

    if (!rg || !rg->arena || !buf) return WEX_RG_E_ARG;
    body64 = wex_rg_body_bytes_for_(rg->num_nodes);
    if (body64 > UINT32_MAX) return WEX_RG_E_FORMAT;
    total = (size_t)(WEX_RG_HEADER_BYTES + body64 + 4u);
    if (cap < total) return WEX_RG_E_CAP;

    /* Header (32 bytes) */
    wex_rg_wr32_(buf + 0u,  WEX_RG_MAGIC);
    wex_rg_wr16_(buf + 4u,  (uint16_t)WEX_RG_VERSION);
    wex_rg_wr16_(buf + 6u,  0u);
    wex_rg_wr32_(buf + 8u,  rg->num_layers);
    wex_rg_wr32_(buf + 12u, rg->num_experts);
    wex_rg_wr16_(buf + 16u, (uint16_t)WEX_RG_MAX_HOPS);
    wex_rg_wr16_(buf + 18u, (uint16_t)WEX_RG_TRANS_SLOTS);
    wex_rg_wr16_(buf + 20u, (uint16_t)WEX_RG_COACT_SLOTS);
    wex_rg_wr16_(buf + 22u, (uint16_t)rg->num_comms);
    wex_rg_wr32_(buf + 24u, rg->active_comm);
    wex_rg_wr32_(buf + 28u, (uint32_t)body64);
    at = WEX_RG_HEADER_BYTES;

    /* Per-node arrays */
    for (i = 0; i < rg->num_nodes; i++, at += 2u) wex_rg_wr16_(buf + at, rg->comm_id[i]);
    for (i = 0; i < rg->num_nodes; i++, at += 4u) wex_rg_wr32_(buf + at, rg->god_score[i]);
    for (i = 0; i < rg->num_nodes; i++, at += 4u) wex_rg_wr32_(buf + at, rg->node_hits[i]);
    for (i = 0; i < rg->num_nodes; i++, at += 2u) wex_rg_wr16_(buf + at, rg->bridge_q8[i]);
    memcpy(buf + at, rg->pinned, rg->num_nodes);
    at += rg->num_nodes;

    /* Transitions */
    nt = (size_t)rg->num_nodes * WEX_RG_MAX_HOPS;
    for (i = 0; i < nt; i++, at += 2u) wex_rg_wr16_(buf + at, rg->trans_obs[i]);
    for (i = 0; i < nt; i++) {
        size_t s;
        for (s = 0; s < WEX_RG_TRANS_SLOTS; s++, at += 4u) {
            wex_rg_wr16_(buf + at,      rg->trans[i].expert[s]);
            wex_rg_wr16_(buf + at + 2u, rg->trans[i].weight[s]);
        }
    }

    /* Co-activations */
    nc = (size_t)rg->num_nodes;
    for (i = 0; i < nc; i++) {
        size_t s;
        for (s = 0; s < WEX_RG_COACT_SLOTS; s++, at += 4u) {
            wex_rg_wr16_(buf + at,      rg->coact[i].expert[s]);
            wex_rg_wr16_(buf + at + 2u, rg->coact[i].weight[s]);
        }
    }

    crc = wex_rg_fnv1a_(buf, at);
    wex_rg_wr32_(buf + at, crc);
    at += 4u;
    if (written) *written = at;
    return WEX_RG_OK;
}

static inline int wex_rg_load_buf(WexRouteGraph *rg, const unsigned char *buf, size_t len) {
    uint32_t magic, layers, experts, active_c, body_bytes, crc_stored, crc_calc;
    uint16_t ver, flags, max_hops, t_slots, c_slots, n_comms;
    uint64_t n64, expected_body;
    WexRouteGraph tmp;
    size_t at, i, nt, nc;
    int rc;

    if (!rg || !buf || len < WEX_RG_HEADER_BYTES + 4u) return WEX_RG_E_FORMAT;

    magic      = wex_rg_rd32_(buf + 0u);
    ver        = wex_rg_rd16_(buf + 4u);
    flags      = wex_rg_rd16_(buf + 6u);
    layers     = wex_rg_rd32_(buf + 8u);
    experts    = wex_rg_rd32_(buf + 12u);
    max_hops   = wex_rg_rd16_(buf + 16u);
    t_slots    = wex_rg_rd16_(buf + 18u);
    c_slots    = wex_rg_rd16_(buf + 20u);
    n_comms    = wex_rg_rd16_(buf + 22u);
    active_c   = wex_rg_rd32_(buf + 24u);
    body_bytes = wex_rg_rd32_(buf + 28u);

    if (magic != WEX_RG_MAGIC || ver != WEX_RG_VERSION || flags != 0u) return WEX_RG_E_FORMAT;
    if (layers == 0u || experts == 0u || layers > 65535u || experts > 65535u) return WEX_RG_E_FORMAT;
    n64 = (uint64_t)layers * (uint64_t)experts;
    if (n64 == 0u || n64 > WEX_RG_MAX_NODES) return WEX_RG_E_FORMAT;
    if (max_hops != WEX_RG_MAX_HOPS || t_slots != WEX_RG_TRANS_SLOTS || c_slots != WEX_RG_COACT_SLOTS) {
        return WEX_RG_E_FORMAT;
    }
    if (n_comms == 0u || n_comms > WEX_RG_MAX_COMMS || active_c >= n_comms) return WEX_RG_E_FORMAT;

    expected_body = wex_rg_body_bytes_for_((uint32_t)n64);
    if ((uint64_t)body_bytes != expected_body) return WEX_RG_E_FORMAT;
    if (len != (size_t)(WEX_RG_HEADER_BYTES + expected_body + 4u)) return WEX_RG_E_FORMAT;

    crc_stored = wex_rg_rd32_(buf + WEX_RG_HEADER_BYTES + (size_t)body_bytes);
    crc_calc   = wex_rg_fnv1a_(buf, WEX_RG_HEADER_BYTES + (size_t)body_bytes);
    if (crc_stored != crc_calc) return WEX_RG_E_CRC;

    rc = wex_rg_init(&tmp, layers, experts);
    if (rc != WEX_RG_OK) return rc;
    tmp.num_comms = n_comms;
    tmp.active_comm = active_c;

    at = WEX_RG_HEADER_BYTES;
    for (i = 0; i < tmp.num_nodes; i++, at += 2u) {
        uint16_t cid = wex_rg_rd16_(buf + at);
        if (cid >= n_comms) { wex_rg_free(&tmp); return WEX_RG_E_FORMAT; }
        tmp.comm_id[i] = cid;
    }
    for (i = 0; i < tmp.num_nodes; i++, at += 4u) tmp.god_score[i] = wex_rg_rd32_(buf + at);
    for (i = 0; i < tmp.num_nodes; i++, at += 4u) tmp.node_hits[i] = wex_rg_rd32_(buf + at);
    for (i = 0; i < tmp.num_nodes; i++, at += 2u) tmp.bridge_q8[i] = wex_rg_rd16_(buf + at);
    for (i = 0; i < tmp.num_nodes; i++, at += 1u) {
        if (buf[at] > 1u) { wex_rg_free(&tmp); return WEX_RG_E_FORMAT; }
        tmp.pinned[i] = buf[at];
    }

    nt = (size_t)tmp.num_nodes * WEX_RG_MAX_HOPS;
    for (i = 0; i < nt; i++, at += 2u) tmp.trans_obs[i] = wex_rg_rd16_(buf + at);
    for (i = 0; i < nt; i++) {
        size_t s;
        for (s = 0; s < WEX_RG_TRANS_SLOTS; s++, at += 4u) {
            uint16_t e = wex_rg_rd16_(buf + at);
            uint16_t w = wex_rg_rd16_(buf + at + 2u);
            if (e != WEX_RG_EMPTY_EXPERT && (uint32_t)e >= experts) {
                wex_rg_free(&tmp);
                return WEX_RG_E_FORMAT;
            }
            tmp.trans[i].expert[s] = e;
            tmp.trans[i].weight[s] = w;
        }
    }

    nc = (size_t)tmp.num_nodes;
    for (i = 0; i < nc; i++) {
        size_t s;
        for (s = 0; s < WEX_RG_COACT_SLOTS; s++, at += 4u) {
            uint16_t e = wex_rg_rd16_(buf + at);
            uint16_t w = wex_rg_rd16_(buf + at + 2u);
            if (e != WEX_RG_EMPTY_EXPERT && (uint32_t)e >= experts) {
                wex_rg_free(&tmp);
                return WEX_RG_E_FORMAT;
            }
            tmp.coact[i].expert[s] = e;
            tmp.coact[i].weight[s] = w;
        }
    }

    /* Atomic swap into caller's graph */
    if (rg->arena) free(rg->arena);
    *rg = tmp;
    return WEX_RG_OK;
}

static inline int wex_rg_save(const WexRouteGraph *rg, const char *path) {
    size_t sz, written = 0u;
    unsigned char *buf;
    FILE *fp;
    int rc;

    if (!rg || !rg->arena || !path || !path[0]) return WEX_RG_E_ARG;
    sz = wex_rg_serialized_size(rg);
    buf = (unsigned char *)malloc(sz);
    if (!buf) return WEX_RG_E_OOM;
    rc = wex_rg_save_buf(rg, buf, sz, &written);
    if (rc != WEX_RG_OK) { free(buf); return rc; }

    fp = fopen(path, "wb");
    if (!fp) { free(buf); return WEX_RG_E_IO; }
    if (fwrite(buf, 1u, written, fp) != written || fclose(fp) != 0) {
        free(buf);
        return WEX_RG_E_IO;
    }
    free(buf);
    return WEX_RG_OK;
}

static inline int wex_rg_load(WexRouteGraph *rg, const char *path) {
    FILE *fp;
    long fsz;
    unsigned char *buf;
    size_t got;
    int rc;

    if (!rg || !path || !path[0]) return WEX_RG_E_ARG;
    fp = fopen(path, "rb");
    if (!fp) return WEX_RG_E_IO;
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return WEX_RG_E_IO; }
    fsz = ftell(fp);
    if (fsz < (long)(WEX_RG_HEADER_BYTES + 4u) || fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return WEX_RG_E_FORMAT;
    }
    buf = (unsigned char *)malloc((size_t)fsz);
    if (!buf) { fclose(fp); return WEX_RG_E_OOM; }
    got = fread(buf, 1u, (size_t)fsz, fp);
    fclose(fp);
    if (got != (size_t)fsz) { free(buf); return WEX_RG_E_IO; }
    rc = wex_rg_load_buf(rg, buf, got);
    free(buf);
    return rc;
}

#ifdef __cplusplus
}
#endif

#endif /* WEX_ROUTE_GRAPH_H */
