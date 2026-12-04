/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* v4_wex_crc_policy.h: the slot choice of deepseek_v4.c's RAM cache of compressed WEX
 * records (COLI_WEX_RAM_CACHE_POLICY=lru|clock). The cache itself is in the Windows-only
 * WEX direct path; this drives the same hit / fill / victim calls as coli_v4_wex_crc_get,
 * in its order, on a small pool:
 *   lru    the scan of before (cell < 0 first, then the oldest unleased stamp), a prefetch
 *          hit restamps as before;
 *   clock  counts +1 saturating at 3, new at 0, the hand takes one off what it passes and
 *          evicts the first zero; leased slots are skipped;
 *   clock prefetch: a hit is no use, a miss takes only a cold slot and spends no count;
 *   a one-shot scan flushes the reused records under lru and not under clock;
 *   a fixed pseudo-random sequence gives the hit counts tools/residency_sim.py's
 *   WexRamPool gives (tests/test_residency_sim.py pins the same numbers). */
#include "../v4_wex_crc_policy.h"
#include <stdio.h>

static int failures;
#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); failures++; } } while (0)

enum { CELLS = 64, MAXS = 32 };
typedef struct {
    V4WexCrcSlot slot[MAXS];
    int index[CELLS], slots, used, hand, policy;
    uint64_t clock;
    unsigned hits, misses, refused;
} Pool;

static void pool_init(Pool *p, int slots, int policy) {
    memset(p, 0, sizeof(*p));
    p->slots = slots; p->policy = policy;
    for (int i = 0; i < CELLS; i++) p->index[i] = -1;
    for (int i = 0; i < MAXS; i++) p->slot[i].cell = -1;
}

/* coli_v4_wex_crc_get's bookkeeping, the lease taken (refs 1) and, with release, given back
 * as a filled coli_v4_wex_crc_done gives it; returns the slot, -1 refused */
static int pool_get(Pool *p, int cell, int kind, int release, int *hit) {
    int s = p->index[cell];
    *hit = s >= 0;
    if (s >= 0) {
        p->slot[s].refs++;
        v4_wex_crc_policy_hit(&p->slot[s], &p->clock, p->policy, kind);
        p->hits++;
    } else {
        if (p->used < p->slots) s = p->used++;
        else {
            s = v4_wex_crc_policy_victim(p->slot, p->slots, &p->hand, p->policy, kind);
            if (s < 0) { p->refused++; return -1; }
            if (p->slot[s].cell >= 0) p->index[p->slot[s].cell] = -1;
        }
        p->slot[s].cell = cell; p->slot[s].refs = 1; p->slot[s].ready = 1;
        v4_wex_crc_policy_fill(&p->slot[s], &p->clock);
        p->index[cell] = s;
        p->misses++;
    }
    if (release) p->slot[s].refs--;
    return s;
}
static int get(Pool *p, int cell, int kind) { int hit; pool_get(p, cell, kind, 1, &hit); return hit; }
static int has(const Pool *p, int cell) { return p->index[cell] >= 0; }

static void t_parse(void) {
    int unknown;
    CHECK(v4_wex_crc_policy_parse(NULL, &unknown) == V4_WEX_CRC_LRU && !unknown);
    CHECK(v4_wex_crc_policy_parse("", &unknown) == V4_WEX_CRC_LRU && !unknown);
    CHECK(v4_wex_crc_policy_parse("lru", &unknown) == V4_WEX_CRC_LRU && !unknown);
    CHECK(v4_wex_crc_policy_parse("clock", &unknown) == V4_WEX_CRC_CLOCK && !unknown);
    CHECK(v4_wex_crc_policy_parse("CLOCK", &unknown) == V4_WEX_CRC_LRU && unknown);
}

static void t_lru(void) {
    Pool p; pool_init(&p, 3, V4_WEX_CRC_LRU);
    get(&p, 1, 0); get(&p, 2, 0); get(&p, 3, 0);
    get(&p, 1, 0);                                  /* 2 is now the oldest */
    CHECK(!get(&p, 4, 0) && !has(&p, 2) && has(&p, 1) && has(&p, 3));
    get(&p, 3, V4_WEX_CRC_PREFETCH);                /* lru: a prefetch hit restamps, as before */
    CHECK(!get(&p, 5, 0) && !has(&p, 1) && has(&p, 3));
    /* a leased slot is skipped, an emptied one (cell -1) taken first */
    int hit, s4 = pool_get(&p, 4, 0, 0, &hit);
    CHECK(hit && s4 >= 0);
    CHECK(!get(&p, 6, 0) && has(&p, 4) && !has(&p, 3));
    p.slot[p.index[5]].cell = -1; p.index[5] = -1;  /* a fill that failed */
    int s = pool_get(&p, 7, 0, 1, &hit);
    CHECK(!hit && p.slot[s].cell == 7 && has(&p, 6) && has(&p, 4));
    for (int i = 0; i < p.slots; i++) p.slot[i].refs = 1;
    CHECK(pool_get(&p, 8, 0, 1, &hit) == -1 && p.refused == 1);
}

static void t_clock_demand(void) {
    Pool p; pool_init(&p, 3, V4_WEX_CRC_CLOCK);
    get(&p, 1, 0); get(&p, 2, 0); get(&p, 3, 0);
    CHECK(p.slot[p.index[1]].count == 0);
    for (int i = 0; i < 5; i++) get(&p, 1, 0);
    CHECK(p.slot[p.index[1]].count == V4_WEX_CRC_COUNT_MAX);   /* saturates at 3 */
    get(&p, 2, 0);                                  /* 2 used again, 3 used once */
    CHECK(!get(&p, 4, 0) && !has(&p, 3) && has(&p, 1) && has(&p, 2));
    CHECK(p.slot[p.index[1]].count == 2 && p.slot[p.index[2]].count == 0);   /* the hand took one off each */
    CHECK(p.slot[p.index[4]].count == 0 && p.hand == 0);
    /* leased: skipped, its count not spent */
    int hit, s1 = pool_get(&p, 1, 0, 0, &hit);     /* count 3, leased */
    CHECK(hit && p.slot[s1].count == 3);
    CHECK(!get(&p, 5, 0) && has(&p, 1) && p.slot[s1].count == 3);
    for (int i = 0; i < p.slots; i++) p.slot[i].refs = 1;
    CHECK(pool_get(&p, 9, 0, 1, &hit) == -1);
}

static void t_clock_prefetch(void) {
    Pool p; pool_init(&p, 3, V4_WEX_CRC_CLOCK);
    get(&p, 1, 0); get(&p, 2, 0); get(&p, 3, 0);
    get(&p, 1, 0); get(&p, 2, 0); get(&p, 3, 0);    /* every count 1: nothing cold */
    int before = p.slot[p.index[2]].count, hand = p.hand;
    CHECK(get(&p, 2, V4_WEX_CRC_PREFETCH) && p.slot[p.index[2]].count == before);   /* a guess is no use */
    int hit;
    CHECK(pool_get(&p, 7, V4_WEX_CRC_PREFETCH, 1, &hit) == -1);   /* refused: the reader stages it */
    CHECK(has(&p, 1) && has(&p, 2) && has(&p, 3) && p.hand == hand);
    for (int i = 0; i < p.slots; i++) CHECK(p.slot[i].count == 1);   /* no count spent */
    /* demand's miss sweeps every count to 0 and evicts 1 at slot 0 (hand 1 after it); a guess
     * then takes the first cold slot from the hand (2's, slot 1), and the hand moves past it */
    CHECK(!get(&p, 4, 0) && !has(&p, 1) && p.index[4] == 0 && p.hand == 1);
    CHECK(!get(&p, 5, V4_WEX_CRC_PREFETCH) && !has(&p, 2) && p.index[5] == 1 && p.hand == 2);
    CHECK(p.slot[p.index[5]].count == 0);
    /* demand's next miss does not take the guess before its layer routes */
    CHECK(!get(&p, 6, 0) && has(&p, 5) && !has(&p, 3) && p.hand == 0);
    /* used, the guess outlives the hand's next pass; unused, it would have been next */
    CHECK(get(&p, 5, 0) && p.slot[p.index[5]].count == 1);
    CHECK(!get(&p, 7, 0) && !has(&p, 4) && p.hand == 1);
    CHECK(!get(&p, 9, 0) && has(&p, 5) && !has(&p, 6) && p.slot[p.index[5]].count == 0);
    /* a correct guess: demand's hit counts it */
    pool_init(&p, 2, V4_WEX_CRC_CLOCK);
    CHECK(!get(&p, 8, V4_WEX_CRC_PREFETCH) && get(&p, 8, 0) && p.slot[p.index[8]].count == 1);
}

/* reused records {0,1} (count 3) and a scan of 8 cells used once: twice the pool, within
 * the hand turns the counts buy (a 9th would take 0) */
static void t_scan(void) {
    for (int policy = 0; policy < 2; policy++) {
        Pool p; pool_init(&p, 4, policy);
        for (int r = 0; r < 4; r++) { get(&p, 0, 0); get(&p, 1, 0); }
        for (int cold = 10; cold < 18; cold++) get(&p, cold, 0);
        int kept = has(&p, 0) + has(&p, 1);
        if (policy == V4_WEX_CRC_LRU) CHECK(kept == 0);
        else CHECK(kept == 2);
    }
}

/* the sequence tests/test_residency_sim.py replays through WexRamPool: 6000 lookups of
 * 64 cells on 16 slots; every third a prefetch of a uniform guess, the demand 85% from a
 * hot eight that moves every 1000, the rest uniform */
static void t_replay_matches_simulator(void) {
    static const unsigned want[2][2] = {{3057u, 0u}, {3482u, 0u}};   /* demand hits, refused */
    for (int policy = 0; policy < 2; policy++) {
        Pool p; pool_init(&p, 16, policy);
        uint32_t x = 12345;
        unsigned demand_hits = 0, refused = 0;
        for (int i = 0; i < 6000; i++) {
            x = x * 1103515245u + 12345u; uint32_t a = (x >> 8) % 100;
            x = x * 1103515245u + 12345u; uint32_t b = (x >> 8) % 64;
            int kind = i % 3 == 2 ? V4_WEX_CRC_PREFETCH : V4_WEX_CRC_DEMAND, hit;
            int cell = kind == V4_WEX_CRC_PREFETCH || a >= 85 ? (int)b : (int)((b % 8 + (i / 1000) * 8) % 64);
            int s = pool_get(&p, cell, kind, 1, &hit);
            if (kind == V4_WEX_CRC_DEMAND && hit) demand_hits++;
            if (s < 0) refused++;
        }
        printf("  replay %s: demand hits %u, refused %u\n",
               policy ? "clock" : "lru", demand_hits, refused);
        CHECK(demand_hits == want[policy][0] && refused == want[policy][1]);
    }
}

int main(void) {
    t_parse();
    t_lru();
    t_clock_demand();
    t_clock_prefetch();
    t_scan();
    t_replay_matches_simulator();
    if (failures) { fprintf(stderr, "v4 wex crc policy: %d failures\n", failures); return 1; }
    puts("v4 wex crc policy: lru as before, clock counts, cold-only prefetch, scan resistance: ok");
    return 0;
}
