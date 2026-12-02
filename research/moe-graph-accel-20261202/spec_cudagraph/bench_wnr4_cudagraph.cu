// SPDX-License-Identifier: Apache-2.0
/* #4b CUDA Graph Capture, Replay & Dynamic Node Update for WNR4-MX v2
 *
 * Compares:
 *   1) Standard direct-launch (wnr4_cuda_launch_recs / wnr4_cuda_launch_recs_ptr)
 *   2) CUDA Graph static replay (cudaStreamBeginCapture -> cudaGraphInstantiateWithFlags -> cudaGraphLaunch)
 *   3) CUDA Graph dynamic parameter update (cudaGraphExecKernelNodeSetParams + cudaGraphLaunch, ZERO recapture!)
 *   4) 48-layer decode burst (simulating 48-layer Qwen3.8 MoE step: standard vs 48x 1-node graph vs
 *      1x 48-node graph vs dynamic node-update rotating through all 64 real records).
 *
 * Build:
 *   research\wnr4-20261121\nvcc.cmd -O3 -std=c++17 -arch=sm_120 -Xcompiler=/O2,/EHsc,/W3
 *       research\moe-graph-accel-20261202\spec_cudagraph\bench_wnr4_cudagraph.cu
 *       -o research\moe-graph-accel-20261202\spec_cudagraph\bench_wnr4_cudagraph.exe
 * Run:
 *   bench_wnr4_cudagraph.exe [path_to_wex4_container] [--label=<Q38_WNR4_V2>] */

#define NOMINMAX
#define _CRT_SECURE_NO_WARNINGS

#include "../../../c/wex4.h"
#include "../../../wnr4/wnr4.h"
#include "../../../wnr4/wnr4_cuda.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
static int fseek64_portable(FILE *f, uint64_t off, int origin) { return _fseeki64(f, (long long)off, origin); }
static uint64_t ftell64_portable(FILE *f) { return (uint64_t)_ftelli64(f); }
#else
static int fseek64_portable(FILE *f, uint64_t off, int origin) { return fseeko(f, (off_t)off, origin); }
static uint64_t ftell64_portable(FILE *f) { return (uint64_t)ftello(f); }
#endif

#define CK(x) do { \
    cudaError_t e_ = (x); \
    if (e_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error at line %d (%s): %s\n", __LINE__, #x, cudaGetErrorString(e_)); \
        exit(1); \
    } \
} while (0)

#define REQ(x) do { \
    if (!(x)) { \
        fprintf(stderr, "FAIL at line %d: %s\n", __LINE__, #x); \
        exit(1); \
    } \
} while (0)

static double now_ms(void) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

static inline uint32_t xorshift32(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return (uint32_t)(s >> 16);
}

struct Dataset {
    std::string source_label;
    bool real_container = false;
    Wnr4Geo g = {};
    uint32_t pb = 0;
    uint32_t G = 0;
    std::vector<unsigned char> blob;
    Wnr4Model model = {};
    std::vector<std::vector<unsigned char>> enc;
    std::vector<std::vector<unsigned char>> expected;
    std::vector<uint32_t> owners;
    ~Dataset() { wnr4_model_free(&model); }
};

/* Load up to n_want real WNR4 expert records from a .wex4 container and CPU-decode them as ground truth. */
static bool load_real_wex4(const char *path, const char *label, uint32_t n_want, Dataset &ds) {
    FILE *f = fopen(path, "rb");
    if (!f) return false;

    REQ(fseek64_portable(f, 0, SEEK_END) == 0);
    const uint64_t file_bytes = ftell64_portable(f);
    REQ(fseek64_portable(f, 0, SEEK_SET) == 0);

    std::vector<unsigned char> page(WEX4_PAGE);
    REQ(fread(page.data(), 1, WEX4_PAGE, f) == WEX4_PAGE);

    Wex4Header h = {};
    REQ(wex4_parse_header(page.data(), file_bytes, &h) == WEX4_OK);

    const size_t idx_len = (size_t)wex4_align(h.index_bytes);
    std::vector<unsigned char> idx_buf(idx_len);
    REQ(fseek64_portable(f, h.index_offset, SEEK_SET) == 0);
    REQ(fread(idx_buf.data(), 1, idx_len, f) == idx_len);

    Wex4View view = {};
    int rc = wex4_open(&h, idx_buf.data(), idx_len, &view);
    if (rc == WEX4_E_EXPERT) {
        h.legacy = WEX4_LEGACY_WNR4_EXPERT;
        rc = wex4_open(&h, idx_buf.data(), idx_len, &view);
    }
    REQ(rc == WEX4_OK);

    /* Collect all WNR4 expert records sharing the primary model blob & geometry. */
    std::vector<uint32_t> candidates;
    uint32_t primary_blob = 0;
    Wex4ExpertGeo ref_eg = {};
    bool have_ref = false;

    for (uint32_t r = 0; r < h.records; r++) {
        Wex4Record rec = {};
        wex4_get_record(&view, r, &rec);
        if (rec.codec != WEX4_CODEC_WNR4 || !(rec.flags & WEX4_REC_EXPERT) || !rec.blob) continue;
        Wex4ExpertGeo eg = {};
        if (wex4_expert_geometry(&view, r, &eg) != WEX4_OK) continue;
        if (!have_ref) {
            primary_blob = rec.blob;
            ref_eg = eg;
            have_ref = true;
        }
        if (rec.blob == primary_blob && eg.kind == ref_eg.kind && eg.raw == ref_eg.raw &&
            eg.scount[0] == ref_eg.scount[0] && eg.scount[1] == ref_eg.scount[1] && eg.scount[2] == ref_eg.scount[2]) {
            candidates.push_back(r);
        }
    }
    REQ(have_ref && candidates.size() >= n_want);

    /* Load WNM4 model blob. */
    Wex4Blob blob_meta = {};
    wex4_get_blob(&view, primary_blob - 1u, &blob_meta);
    ds.blob.resize((size_t)blob_meta.bytes);
    REQ(fseek64_portable(f, blob_meta.offset, SEEK_SET) == 0);
    REQ(fread(ds.blob.data(), 1, ds.blob.size(), f) == ds.blob.size());
    REQ(wnr4_model_open(ds.blob.data(), ds.blob.size(), &ds.model) == 0);
    REQ(wnr4_geo(&ds.g, ref_eg.kind, ref_eg.scount, ref_eg.scols, ref_eg.soff, ref_eg.woff) == 0);
    ds.pb = ds.model.pb;

    /* Evenly stride across layers/experts to get 64 diverse real records. */
    ds.enc.resize(n_want);
    ds.expected.resize(n_want);
    ds.owners.resize(n_want);

    const size_t stride = candidates.size() / n_want;
    for (uint32_t i = 0; i < n_want; i++) {
        const uint32_t r = candidates[i * stride];
        Wex4Record rec = {};
        wex4_get_record(&view, r, &rec);
        ds.enc[i].resize(rec.stored);
        ds.owners[i] = rec.owner;
        REQ(fseek64_portable(f, rec.offset, SEEK_SET) == 0);
        REQ(fread(ds.enc[i].data(), 1, rec.stored, f) == rec.stored);
        Wnr4Record parsed = {};
        REQ(wnr4_parse(ds.enc[i].data(), ds.enc[i].size(), &ds.g, &parsed) == 0);
        if (i == 0) ds.G = parsed.G;
        REQ(parsed.G == ds.G);
        REQ(parsed.model_id == ds.model.id);
    }
    fclose(f);

    /* Decode all 64 real records on CPU in parallel to establish 100% bit-exact reference. */
    const uint32_t nthr = std::min<uint32_t>(n_want, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (uint32_t tid = 0; tid < nthr; tid++) {
        pool.emplace_back([&, tid]() {
            for (uint32_t i = tid; i < n_want; i += nthr) {
                ds.expected[i].resize((size_t)ds.g.raw);
                uint32_t err = wnr4_decode(&ds.model, &ds.g, ds.enc[i].data(), ds.enc[i].size(),
                                           ds.owners[i], ds.expected[i].data(), 1);
                REQ(err == 0u);
            }
        });
    }
    for (auto &th : pool) th.join();

    ds.source_label = label ? std::string(label) : std::string("<Q38_WNR4_V2>");
    ds.real_container = true;
    return true;
}

/* Synthetic fallback matching Qwen3.8 MXFP4 G=32 pb=5 shape if container is absent. */
static void build_synthetic_q38(uint32_t n_want, Dataset &ds) {
    const uint32_t sc[3] = {51200u, 51200u, 51200u};
    const uint32_t cols[3] = {80u, 20u, 80u};
    const uint32_t so[3] = {0u, sc[0], sc[0] + sc[1]};
    const uint32_t wo[3] = {so[2] + sc[2], so[2] + sc[2] + sc[0] * 16u, so[2] + sc[2] + (sc[0] + sc[1]) * 16u};
    REQ(wnr4_geo(&ds.g, 0u, sc, cols, so, wo) == 0);
    ds.pb = 5u;
    ds.G = 32u;

    auto gen_slab = [&](unsigned char *raw, uint64_t seed) {
        uint64_t rng = seed ? seed : 0x9E3779B97F4A7C15ull;
        memset(raw, 0, (size_t)ds.g.raw);
        for (uint32_t m = 0; m < 3u; m++) {
            for (uint32_t i = 0; i < ds.g.scount[m]; i++) {
                raw[ds.g.soff[m] + i] = (unsigned char)(120u + (xorshift32(rng) % 100u < 35u ? 1u : 0u));
            }
            for (uint32_t c = 0; c < ds.g.cells[m]; c++) {
                for (uint32_t k = 0; k < 32u; k++) {
                    uint32_t r = xorshift32(rng) % 100u;
                    uint32_t a = r < 12 ? 0 : r < 30 ? 1 : r < 48 ? 2 : r < 63 ? 3 : r < 78 ? 4 : r < 89 ? 5 : r < 96 ? 6 : 7;
                    uint32_t x = a | (xorshift32(rng) & 8u);
                    if (x == 8u) x = 0u;
                    raw[ds.g.woff[m] + (size_t)c * 16u + k / 2u] |= (unsigned char)(x << ((k & 1u) * 4u));
                }
            }
        }
    };

    std::vector<uint64_t> counts(wnr4_counts_words(0u, ds.pb), 0u);
    std::vector<unsigned char> raw((size_t)ds.g.raw), coded((size_t)ds.g.raw);
    for (uint32_t i = 0; i < 4u; i++) {
        gen_slab(raw.data(), 0x123456789ABCDEF0ull ^ ((uint64_t)(i + 1u) * 0x9E3779B97F4A7C15ull));
        (void)wnr4_prepare(&ds.g, raw.data(), coded.data(), 1, nullptr);
        unsigned char a[3];
        for (int m = 0; m < 3; m++) a[m] = wnr4_anchor(coded.data() + ds.g.soff[m], ds.g.scount[m]);
        wnr4_count(&ds.g, coded.data(), a, ds.pb, counts.data());
    }
    ds.blob.resize(wnr4_model_bytes(0u, ds.pb));
    wnr4_model_build(0u, ds.pb, counts.data(), ds.blob.data());
    REQ(wnr4_model_open(ds.blob.data(), ds.blob.size(), &ds.model) == 0);

    ds.enc.resize(n_want);
    ds.expected.resize(n_want);
    ds.owners.resize(n_want);
    const size_t cap = (size_t)ds.g.raw * 2u + 65536u;
    const uint32_t nthr = std::min<uint32_t>(n_want, std::max<uint32_t>(1u, std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    for (uint32_t tid = 0; tid < nthr; tid++) {
        pool.emplace_back([&, tid]() {
            std::vector<unsigned char> tcoded((size_t)ds.g.raw), encbuf(cap);
            for (uint32_t i = tid; i < n_want; i += nthr) {
                ds.expected[i].resize((size_t)ds.g.raw);
                gen_slab(ds.expected[i].data(), 0xFEDCBA9876543210ull ^ ((uint64_t)(i + 1u) * 0xBF58476D1CE4E5B9ull));
                uint32_t flags = wnr4_prepare(&ds.g, ds.expected[i].data(), tcoded.data(), 1, nullptr);
                ds.owners[i] = (i << 16) | (i & 0xffu);
                size_t nb = wnr4_encode(&ds.model, &ds.g, tcoded.data(), flags, ds.owners[i], ds.G, encbuf.data(), cap);
                REQ(nb > 0 && !(nb & 4095u));
                ds.enc[i].assign(encbuf.data(), encbuf.data() + nb);
            }
        });
    }
    for (auto &th : pool) th.join();

    ds.source_label = "<SYNTH_Q38_MXFP4_G32_PB5>";
    ds.real_container = false;
}

/* Build Wnr4CudaBatchGeo and direct record descriptor list for a slice of record indices. */
static void build_batch_descriptors(
    const Dataset &ds,
    const std::vector<uint32_t> &rec_indices,
    const unsigned char *drec_base,
    const std::vector<size_t> &rec_at,
    unsigned char *ds_buf,
    unsigned char *dw_buf,
    size_t slab_s,
    size_t slab_w,
    const std::vector<uint32_t> &dst_slots,
    Wnr4CudaBatchGeo &bg,
    uint32_t &W_out,
    std::vector<Wnr4CudaDirectRec> &mrecs) {

    const uint32_t b = (uint32_t)rec_indices.size();
    const size_t w0b = (size_t)ds.g.cells[0] * 16u;
    const size_t w1b = (size_t)ds.g.cells[1] * 16u;
    mrecs.resize(b);
    Wnr4Record r0 = {};

    for (uint32_t i = 0; i < b; i++) {
        const uint32_t ri = rec_indices[i];
        const uint32_t slot = dst_slots[i];
        Wnr4Record r = {};
        REQ(wnr4_parse(ds.enc[ri].data(), ds.enc[ri].size(), &ds.g, &r) == 0);
        if (i == 0) r0 = r;
        Wnr4CudaDirectRec d = {};
        d.rec = drec_base + rec_at[ri];
        d.dst_s[0] = ds_buf + slab_s * slot;
        d.dst_s[1] = d.dst_s[0] + ds.g.scount[0];
        d.dst_s[2] = d.dst_s[1] + ds.g.scount[1];
        d.dst_w[0] = dw_buf + slab_w * slot;
        d.dst_w[1] = d.dst_w[0] + w0b;
        d.dst_w[2] = d.dst_w[1] + w1b;
        d.owner = r.owner;
        d.flags = r.flags;
        d.anchors = (uint32_t)r.anchor[0] | ((uint32_t)r.anchor[1] << 8) | ((uint32_t)r.anchor[2] << 16);
        d.rec_idx = i;
        d.data_at = (uint32_t)(r.data - ds.enc[ri].data());
        d.payload = r.payload;
        mrecs[i] = d;
    }

    const size_t tiles = (size_t)r0.ntiles * b;
    W_out = wnr4_cuda_choose_warps(tiles);
    memset(&bg, 0, sizeof(bg));
    bg.kind = ds.g.kind;
    bg.G = ds.G;
    bg.nrecs = b;
    for (uint32_t m = 0; m < 3u; m++) {
        bg.cells[m] = ds.g.cells[m];
        bg.scols[m] = ds.g.scols[m];
    }
    for (uint32_t m = 0; m < 4u; m++) bg.tile_base[m] = r0.tile_base[m];
    uint32_t blk = 0u;
    for (uint32_t m = 0; m < 3u; m++) {
        bg.mat_blocks[m] = blk;
        const uint32_t mt = (bg.tile_base[m + 1u] - bg.tile_base[m]) * b;
        blk += (mt + W_out - 1u) / W_out;
    }
    bg.mat_blocks[3] = blk;
}

/* Extract the single kernel node and its cudaKernelNodeParams from a captured single-kernel graph. */
static void extract_single_kernel_node(cudaGraph_t graph, cudaGraphNode_t &knode, cudaKernelNodeParams &kparams) {
    size_t num_nodes = 0;
    CK(cudaGraphGetNodes(graph, nullptr, &num_nodes));
    REQ(num_nodes >= 1u);
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    CK(cudaGraphGetNodes(graph, nodes.data(), &num_nodes));
    bool found = false;
    for (size_t i = 0; i < num_nodes; i++) {
        cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
        CK(cudaGraphNodeGetType(nodes[i], &t));
        if (t == cudaGraphNodeTypeKernel) {
            REQ(!found);
            knode = nodes[i];
            CK(cudaGraphKernelNodeGetParams(knode, &kparams));
            found = true;
        }
    }
    REQ(found);
}

/* Extract all kernel nodes in execution order from a captured multi-launch stream graph. */
static void extract_all_kernel_nodes(
    cudaGraph_t graph,
    std::vector<cudaGraphNode_t> &knodes,
    std::vector<cudaKernelNodeParams> &kparams) {

    size_t num_nodes = 0;
    CK(cudaGraphGetNodes(graph, nullptr, &num_nodes));
    std::vector<cudaGraphNode_t> nodes(num_nodes);
    CK(cudaGraphGetNodes(graph, nodes.data(), &num_nodes));
    knodes.clear();
    kparams.clear();
    for (size_t i = 0; i < num_nodes; i++) {
        cudaGraphNodeType t = cudaGraphNodeTypeEmpty;
        CK(cudaGraphNodeGetType(nodes[i], &t));
        if (t == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams kp = {};
            CK(cudaGraphKernelNodeGetParams(nodes[i], &kp));
            knodes.push_back(nodes[i]);
            kparams.push_back(kp);
        }
    }
}

static double median_val(std::vector<double> &v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);

    const char *container_path = nullptr;
    const char *container_label = "<Q38_WNR4_V2>";
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--label=", 8)) container_label = argv[i] + 8;
        else if (!container_path) container_path = argv[i];
    }

    cudaDeviceProp prop = {};
    CK(cudaGetDeviceProperties(&prop, 0));
    int l2_bytes = 0;
    CK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, 0));

    printf("=== #4b CUDA Graph Capture & Replay for WNR4-MX v2 ===\n");
    printf("GPU: %s (SM %d.%d, %d SMs, L2 %d MiB)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, l2_bytes >> 20);

    const uint32_t N = 64u;
    Dataset ds;
    bool loaded_real = false;
    if (container_path && container_path[0]) {
        loaded_real = load_real_wex4(container_path, container_label, N, ds);
    }
    if (!loaded_real) {
        build_synthetic_q38(N, ds);
    }

    const size_t raw = (size_t)ds.g.raw;
    double sum_stored = 0.0;
    for (uint32_t i = 0; i < N; i++) sum_stored += (double)ds.enc[i].size();
    printf("Dataset: %s (%s) | records=%u | kind=%s pb=%u G=%u | raw=%zu B | stored/raw=%.5f\n\n",
           ds.source_label.c_str(),
           ds.real_container ? "REAL_WEX4_CONTAINER" : "SYNTHETIC_FALLBACK",
           N, ds.g.kind ? "NV" : "MX", ds.pb, ds.G, raw, sum_stored / ((double)raw * N));

    /* Upload model tables and all 64 encoded records to device VRAM. */
    std::vector<unsigned char> tab_img(wnr4_cuda_table_bytes(&ds.model));
    wnr4_cuda_table_image(&ds.model, tab_img.data());
    unsigned char *dtab = nullptr;
    CK(cudaMalloc(&dtab, tab_img.size()));
    CK(cudaMemcpy(dtab, tab_img.data(), tab_img.size(), cudaMemcpyHostToDevice));
    Wnr4CudaTables tab = {};
    wnr4_cuda_tables_view(&ds.model, dtab, &tab);

    size_t tot_enc = 0u;
    std::vector<size_t> rec_at(N);
    for (uint32_t i = 0; i < N; i++) {
        rec_at[i] = tot_enc;
        tot_enc += (ds.enc[i].size() + 255u) & ~(size_t)255u;
    }
    unsigned char *drec = nullptr;
    CK(cudaMalloc(&drec, tot_enc));
    {
        std::vector<unsigned char> hpack(tot_enc, 0);
        for (uint32_t i = 0; i < N; i++) memcpy(hpack.data() + rec_at[i], ds.enc[i].data(), ds.enc[i].size());
        CK(cudaMemcpy(drec, hpack.data(), tot_enc, cudaMemcpyHostToDevice));
    }

    const size_t sc_bytes = (size_t)ds.g.scount[0] + ds.g.scount[1] + ds.g.scount[2];
    const size_t w0b = (size_t)ds.g.cells[0] * 16u;
    const size_t w1b = (size_t)ds.g.cells[1] * 16u;
    const size_t w2b = (size_t)ds.g.cells[2] * 16u;
    const size_t wt_bytes = w0b + w1b + w2b;
    const size_t slab_s = (sc_bytes + 255u) & ~(size_t)255u;
    const size_t slab_w = (wt_bytes + 255u) & ~(size_t)255u;

    unsigned char *ds_buf = nullptr, *dw_buf = nullptr, *dflush = nullptr;
    uint32_t *derr = nullptr;
    const size_t flush_bytes = 2u * (size_t)l2_bytes + (1u << 20);
    CK(cudaMalloc(&ds_buf, slab_s * N));
    CK(cudaMalloc(&dw_buf, slab_w * N));
    CK(cudaMalloc(&derr, 4u * N));
    CK(cudaMalloc(&dflush, flush_bytes));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    auto verify_slots = [&](const std::vector<uint32_t> &rec_ids, const std::vector<uint32_t> &slots) {
        std::vector<unsigned char> hs(sc_bytes), hw(wt_bytes);
        for (size_t i = 0; i < rec_ids.size(); i++) {
            const uint32_t ri = rec_ids[i];
            const uint32_t sl = slots[i];
            CK(cudaMemcpy(hs.data(), ds_buf + slab_s * sl, sc_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hw.data(), dw_buf + slab_w * sl, wt_bytes, cudaMemcpyDeviceToHost));
            REQ(memcmp(hs.data(), ds.expected[ri].data() + ds.g.soff[0], sc_bytes) == 0);
            REQ(memcmp(hw.data(), ds.expected[ri].data() + ds.g.woff[0], wt_bytes) == 0);
        }
    };

    auto check_no_errors = [&](uint32_t b) {
        std::vector<uint32_t> herr(b);
        CK(cudaMemcpy(herr.data(), derr, 4u * b, cudaMemcpyDeviceToHost));
        for (uint32_t i = 0; i < b; i++) REQ(herr[i] == 0u);
    };

    /* =====================================================================
     * 1. BIT-EXACT CORRECTNESS: Static Replay + Dynamic Node-Update across ALL 64 records
     * ===================================================================== */
    printf("=== 1. Bit-Exact Verification (CPU == GPU CUDA Graph) ===\n");
    {
        /* 1a. Static replay at b=64 (ptr kernel) covering all 64 real records */
        std::vector<uint32_t> all_ids(N), all_slots(N), rev_ids(N);
        for (uint32_t i = 0; i < N; i++) {
            all_ids[i] = i;
            all_slots[i] = i;
            rev_ids[i] = N - 1u - i;
        }
        Wnr4CudaBatchGeo bg64 = {};
        uint32_t W64 = 0;
        std::vector<Wnr4CudaDirectRec> mrecs_fwd, mrecs_rev;
        build_batch_descriptors(ds, all_ids, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, all_slots, bg64, W64, mrecs_fwd);
        build_batch_descriptors(ds, rev_ids, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, all_slots, bg64, W64, mrecs_rev);

        Wnr4CudaDirectRec *dm_fwd = nullptr, *dm_rev = nullptr;
        CK(cudaMalloc(&dm_fwd, sizeof(Wnr4CudaDirectRec) * N));
        CK(cudaMalloc(&dm_rev, sizeof(Wnr4CudaDirectRec) * N));
        CK(cudaMemcpy(dm_fwd, mrecs_fwd.data(), sizeof(Wnr4CudaDirectRec) * N, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dm_rev, mrecs_rev.data(), sizeof(Wnr4CudaDirectRec) * N, cudaMemcpyHostToDevice));

        cudaGraph_t g64 = nullptr;
        cudaGraphExec_t ge64 = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CK(wnr4_cuda_launch_recs_ptr(tab, bg64, dm_fwd, W64, derr, stream));
        CK(cudaStreamEndCapture(stream, &g64));
        cudaGraphNode_t kn64 = nullptr;
        cudaKernelNodeParams kp64 = {};
        extract_single_kernel_node(g64, kn64, kp64);
        CK(cudaGraphInstantiateWithFlags(&ge64, g64, 0));

        /* Static replay verify */
        CK(cudaMemsetAsync(derr, 0, 4u * N, stream));
        CK(cudaMemsetAsync(ds_buf, 0x5A, slab_s * N, stream));
        CK(cudaMemsetAsync(dw_buf, 0x5A, slab_w * N, stream));
        CK(cudaGraphLaunch(ge64, stream));
        CK(cudaStreamSynchronize(stream));
        check_no_errors(N);
        verify_slots(all_ids, all_slots);
        printf("  Static replay (b=64, ptr kernel): 64/64 records bit-exact PASS\n");

        /* Dynamic pointer update verify (swap dm_fwd -> dm_rev, ZERO recapture!) */
        CK(cudaMemsetAsync(derr, 0, 4u * N, stream));
        CK(cudaMemsetAsync(ds_buf, 0xA5, slab_s * N, stream));
        CK(cudaMemsetAsync(dw_buf, 0xA5, slab_w * N, stream));
        void *args64[4] = {&bg64, &dm_rev, &tab, &derr};
        kp64.kernelParams = args64;
        CK(cudaGraphExecKernelNodeSetParams(ge64, kn64, &kp64));
        CK(cudaGraphLaunch(ge64, stream));
        CK(cudaStreamSynchronize(stream));
        check_no_errors(N);
        verify_slots(rev_ids, all_slots);
        printf("  Dynamic SetParams (b=64, ptr swap reversed order): 64/64 records bit-exact PASS\n");

        CK(cudaGraphExecDestroy(ge64));
        CK(cudaGraphDestroy(g64));
        CK(cudaFree(dm_fwd));
        CK(cudaFree(dm_rev));
    }

    {
        /* 1b. Dynamic inline-args rotation at b=1: capture ONCE on record 0, rotate across ALL 64 records! */
        Wnr4CudaBatchGeo bg1 = {};
        uint32_t W1 = 0;
        std::vector<Wnr4CudaDirectRec> m0;
        build_batch_descriptors(ds, {0u}, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, {0u}, bg1, W1, m0);
        Wnr4InlineRecs irecs1 = {};
        irecs1.r[0] = m0[0];

        cudaGraph_t g1 = nullptr;
        cudaGraphExec_t ge1 = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CK(wnr4_cuda_launch_recs(tab, bg1, irecs1, W1, derr, stream));
        CK(cudaStreamEndCapture(stream, &g1));
        cudaGraphNode_t kn1 = nullptr;
        cudaKernelNodeParams kp1 = {};
        extract_single_kernel_node(g1, kn1, kp1);
        CK(cudaGraphInstantiateWithFlags(&ge1, g1, 0));

        CK(cudaMemsetAsync(derr, 0, 4u * N, stream));
        CK(cudaMemsetAsync(ds_buf, 0x5A, slab_s * N, stream));
        CK(cudaMemsetAsync(dw_buf, 0x5A, slab_w * N, stream));

        std::vector<uint32_t> all_ids(N), all_slots(N);
        for (uint32_t i = 0; i < N; i++) {
            all_ids[i] = i;
            all_slots[i] = i;
            Wnr4CudaBatchGeo bgt = {};
            uint32_t Wt = 0;
            std::vector<Wnr4CudaDirectRec> mi;
            build_batch_descriptors(ds, {i}, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, {i}, bgt, Wt, mi);
            REQ(Wt == W1);
            Wnr4InlineRecs ir = {};
            ir.r[0] = mi[0];
            void *args1[4] = {&bg1, &ir, &tab, &derr};
            kp1.kernelParams = args1;
            CK(cudaGraphExecKernelNodeSetParams(ge1, kn1, &kp1));
            CK(cudaGraphLaunch(ge1, stream));
            CK(cudaStreamSynchronize(stream));
            check_no_errors(1u);
        }
        verify_slots(all_ids, all_slots);
        printf("  Dynamic SetParams (b=1, inline kernel, 1 graph rotated across 64 records): 64/64 records bit-exact PASS\n");

        CK(cudaGraphExecDestroy(ge1));
        CK(cudaGraphDestroy(g1));
    }

    {
        /* 1c. Dynamic inline-args rotation at b=8 across 8 chunks = all 64 real records */
        std::vector<uint32_t> init_ids = {0, 1, 2, 3, 4, 5, 6, 7};
        Wnr4CudaBatchGeo bg8 = {};
        uint32_t W8 = 0;
        std::vector<Wnr4CudaDirectRec> m8;
        build_batch_descriptors(ds, init_ids, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, init_ids, bg8, W8, m8);
        Wnr4InlineRecs irecs8 = {};
        memcpy(irecs8.r, m8.data(), sizeof(Wnr4CudaDirectRec) * 8u);

        cudaGraph_t g8 = nullptr;
        cudaGraphExec_t ge8 = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CK(wnr4_cuda_launch_recs(tab, bg8, irecs8, W8, derr, stream));
        CK(cudaStreamEndCapture(stream, &g8));
        cudaGraphNode_t kn8 = nullptr;
        cudaKernelNodeParams kp8 = {};
        extract_single_kernel_node(g8, kn8, kp8);
        CK(cudaGraphInstantiateWithFlags(&ge8, g8, 0));

        CK(cudaMemsetAsync(derr, 0, 4u * N, stream));
        CK(cudaMemsetAsync(ds_buf, 0xA5, slab_s * N, stream));
        CK(cudaMemsetAsync(dw_buf, 0xA5, slab_w * N, stream));

        std::vector<uint32_t> all_ids(N), all_slots(N);
        for (uint32_t chunk = 0; chunk < 8u; chunk++) {
            std::vector<uint32_t> ids(8u), slots(8u);
            for (uint32_t k = 0; k < 8u; k++) {
                ids[k] = chunk * 8u + k;
                slots[k] = chunk * 8u + k;
                all_ids[chunk * 8u + k] = ids[k];
                all_slots[chunk * 8u + k] = slots[k];
            }
            Wnr4CudaBatchGeo bgt = {};
            uint32_t Wt = 0;
            std::vector<Wnr4CudaDirectRec> mc;
            build_batch_descriptors(ds, ids, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, slots, bgt, Wt, mc);
            REQ(Wt == W8);
            Wnr4InlineRecs ir = {};
            memcpy(ir.r, mc.data(), sizeof(Wnr4CudaDirectRec) * 8u);
            void *args8[4] = {&bg8, &ir, &tab, &derr};
            kp8.kernelParams = args8;
            CK(cudaGraphExecKernelNodeSetParams(ge8, kn8, &kp8));
            CK(cudaGraphLaunch(ge8, stream));
            CK(cudaStreamSynchronize(stream));
            check_no_errors(8u);
        }
        verify_slots(all_ids, all_slots);
        printf("  Dynamic SetParams (b=8, inline kernel, 8 rotated chunks): 64/64 records bit-exact PASS\n\n");

        CK(cudaGraphExecDestroy(ge8));
        CK(cudaGraphDestroy(g8));
    }

    /* =====================================================================
     * 2. L2-FLUSHED SINGLE-LAUNCH BENCHMARK (b = 1, 4, 8, 16, 32, 64)
     * ===================================================================== */
    printf("=== 2. Single-Batch Kernel Benchmark (L2 %d MiB flushed, median of 25) ===\n", l2_bytes >> 20);
    printf("  %5s | %4s | %19s | %19s | %19s | %10s\n",
           "batch", "W", "Standard (ms GB/s)", "GraphStatic (ms GB/s)", "GraphDynUpd (ms GB/s)", "Cap+Inst us");
    printf("  ------+------+---------------------+---------------------+---------------------+-----------\n");

    const std::vector<uint32_t> batches = {1u, 4u, 8u, 16u, 32u, 64u};
    const int ITERS = 25;

    for (uint32_t b : batches) {
        std::vector<uint32_t> ids0(b), ids1(b), slots(b);
        for (uint32_t i = 0; i < b; i++) {
            ids0[i] = i;
            ids1[i] = (i + b) % N;
            slots[i] = i;
        }
        Wnr4CudaBatchGeo bg = {};
        uint32_t W = 0;
        std::vector<Wnr4CudaDirectRec> m0, m1;
        build_batch_descriptors(ds, ids0, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, slots, bg, W, m0);
        build_batch_descriptors(ds, ids1, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, slots, bg, W, m1);

        Wnr4InlineRecs ir0 = {}, ir1 = {};
        Wnr4CudaDirectRec *dm0 = nullptr, *dm1 = nullptr;
        if (b <= WNR4_CUDA_INLINE_RECS) {
            memcpy(ir0.r, m0.data(), sizeof(Wnr4CudaDirectRec) * b);
            memcpy(ir1.r, m1.data(), sizeof(Wnr4CudaDirectRec) * b);
        } else {
            CK(cudaMalloc(&dm0, sizeof(Wnr4CudaDirectRec) * b));
            CK(cudaMalloc(&dm1, sizeof(Wnr4CudaDirectRec) * b));
            CK(cudaMemcpy(dm0, m0.data(), sizeof(Wnr4CudaDirectRec) * b, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dm1, m1.data(), sizeof(Wnr4CudaDirectRec) * b, cudaMemcpyHostToDevice));
        }

        /* Measure one-time Capture + Instantiate latency */
        double t_cap0 = now_ms();
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t graphExec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (b <= WNR4_CUDA_INLINE_RECS) CK(wnr4_cuda_launch_recs(tab, bg, ir0, W, derr, stream));
        else CK(wnr4_cuda_launch_recs_ptr(tab, bg, dm0, W, derr, stream));
        CK(cudaStreamEndCapture(stream, &graph));
        cudaGraphNode_t knode = nullptr;
        cudaKernelNodeParams kparams = {};
        extract_single_kernel_node(graph, knode, kparams);
        CK(cudaGraphInstantiateWithFlags(&graphExec, graph, 0));
        double cap_inst_us = (now_ms() - t_cap0) * 1e3;

        CK(cudaMemsetAsync(derr, 0, 4u * b, stream));
        CK(cudaStreamSynchronize(stream));

        /* 2a. Standard direct-launch (L2 flushed) */
        std::vector<double> t_std, t_gst, t_gdn;
        for (int it = 0; it < ITERS + 2; it++) {
            CK(cudaMemsetAsync(dflush, it, flush_bytes, stream));
            CK(cudaEventRecord(e0, stream));
            if (b <= WNR4_CUDA_INLINE_RECS) CK(wnr4_cuda_launch_recs(tab, bg, ir0, W, derr, stream));
            else CK(wnr4_cuda_launch_recs_ptr(tab, bg, dm0, W, derr, stream));
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 2) t_std.push_back((double)ms);
        }

        /* 2b. CUDA Graph static replay (L2 flushed) */
        for (int it = 0; it < ITERS + 2; it++) {
            CK(cudaMemsetAsync(dflush, it + 33, flush_bytes, stream));
            CK(cudaEventRecord(e0, stream));
            CK(cudaGraphLaunch(graphExec, stream));
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 2) t_gst.push_back((double)ms);
        }

        /* 2c. CUDA Graph dynamic SetParams + replay (L2 flushed, rotating records every iter) */
        for (int it = 0; it < ITERS + 2; it++) {
            CK(cudaMemsetAsync(dflush, it + 66, flush_bytes, stream));
            if (b <= WNR4_CUDA_INLINE_RECS) {
                Wnr4InlineRecs &ir_cur = (it & 1) ? ir1 : ir0;
                void *args[4] = {&bg, &ir_cur, &tab, &derr};
                kparams.kernelParams = args;
                CK(cudaGraphExecKernelNodeSetParams(graphExec, knode, &kparams));
            } else {
                Wnr4CudaDirectRec *dm_cur = (it & 1) ? dm1 : dm0;
                void *args[4] = {&bg, &dm_cur, &tab, &derr};
                kparams.kernelParams = args;
                CK(cudaGraphExecKernelNodeSetParams(graphExec, knode, &kparams));
            }
            CK(cudaEventRecord(e0, stream));
            CK(cudaGraphLaunch(graphExec, stream));
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (it >= 2) t_gdn.push_back((double)ms);
        }

        check_no_errors(b);
        double m_std = median_val(t_std);
        double m_gst = median_val(t_gst);
        double m_gdn = median_val(t_gdn);
        double bytes_mb = (double)raw * (double)b / 1e6; /* raw*b / ms / 1e6 = GB/s */
        printf("  b=%3u | W=%2u | %6.3f ms %6.1f GB/s | %6.3f ms %6.1f GB/s | %6.3f ms %6.1f GB/s | %8.1f us\n",
               b, W,
               m_std, bytes_mb / m_std,
               m_gst, bytes_mb / m_gst,
               m_gdn, bytes_mb / m_gdn,
               cap_inst_us);

        CK(cudaGraphExecDestroy(graphExec));
        CK(cudaGraphDestroy(graph));
        if (dm0) CK(cudaFree(dm0));
        if (dm1) CK(cudaFree(dm1));
    }

    /* =====================================================================
     * 3. HOST-TIMED 48-LAYER DECODE BURST (b = 1, 4, 8; hot/back-to-back)
     * ===================================================================== */
    printf("\n=== 3. Host-Timed 48-Layer Decode Burst (48 back-to-back launches, median of 25) ===\n");
    printf("  Simulates 48 MoE layers per token step where CUDA launch & WDDM submission overhead matter most.\n");
    const uint32_t LAYERS = 48u;
    const std::vector<uint32_t> burst_batches = {1u, 4u, 8u};

    for (uint32_t b : burst_batches) {
        /* Pre-build 48 distinct layer descriptors rotating across all 64 real records. */
        Wnr4CudaBatchGeo bg = {};
        uint32_t W = 0;
        std::vector<Wnr4InlineRecs> layer_irecs(LAYERS);
        for (uint32_t L = 0; L < LAYERS; L++) {
            std::vector<uint32_t> ids(b), slots(b);
            for (uint32_t i = 0; i < b; i++) {
                ids[i] = (L * b + i) % N;
                slots[i] = i; /* reuse active-layer output buffer (like an inference engine layer scratch) */
            }
            std::vector<Wnr4CudaDirectRec> m;
            build_batch_descriptors(ds, ids, drec, rec_at, ds_buf, dw_buf, slab_s, slab_w, slots, bg, W, m);
            memset(&layer_irecs[L], 0, sizeof(Wnr4InlineRecs));
            memcpy(layer_irecs[L].r, m.data(), sizeof(Wnr4CudaDirectRec) * b);
        }

        /* Graph A_vec: 48 pre-instantiated 1-layer graphs (exact same 48 real-record layers as standard) */
        std::vector<cudaGraph_t> g1_vec(LAYERS, nullptr);
        std::vector<cudaGraphExec_t> ge1_vec(LAYERS, nullptr);
        for (uint32_t L = 0; L < LAYERS; L++) {
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CK(wnr4_cuda_launch_recs(tab, bg, layer_irecs[L], W, derr, stream));
            CK(cudaStreamEndCapture(stream, &g1_vec[L]));
            CK(cudaGraphInstantiateWithFlags(&ge1_vec[L], g1_vec[L], 0));
        }

        /* Graph A_dyn: single 1-layer graph updated dynamically across all 48 layers */
        cudaGraph_t g1_dyn = nullptr;
        cudaGraphExec_t ge1_dyn = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CK(wnr4_cuda_launch_recs(tab, bg, layer_irecs[0], W, derr, stream));
        CK(cudaStreamEndCapture(stream, &g1_dyn));
        cudaGraphNode_t kn1 = nullptr;
        cudaKernelNodeParams kp1 = {};
        extract_single_kernel_node(g1_dyn, kn1, kp1);
        CK(cudaGraphInstantiateWithFlags(&ge1_dyn, g1_dyn, 0));

        /* Graph B: 48-layer captured burst graph (1x cudaGraphLaunch for all 48 layers!) */
        double t_cap48 = now_ms();
        cudaGraph_t g48 = nullptr;
        cudaGraphExec_t ge48 = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint32_t L = 0; L < LAYERS; L++) {
            CK(wnr4_cuda_launch_recs(tab, bg, layer_irecs[L], W, derr, stream));
        }
        CK(cudaStreamEndCapture(stream, &g48));
        std::vector<cudaGraphNode_t> kn48;
        std::vector<cudaKernelNodeParams> kp48;
        extract_all_kernel_nodes(g48, kn48, kp48);
        REQ(kn48.size() == LAYERS);
        CK(cudaGraphInstantiateWithFlags(&ge48, g48, 0));
        double cap48_us = (now_ms() - t_cap48) * 1e3;

        CK(cudaMemsetAsync(derr, 0, 4u * b, stream));
        CK(cudaStreamSynchronize(stream));

        std::vector<double> h_std, g_std, sub_std;
        std::vector<double> h_st1, g_st1, sub_st1;
        std::vector<double> h_st48, g_st48, sub_st48;
        std::vector<double> h_dn1, g_dn1, sub_dn1;
        std::vector<double> h_dn48, g_dn48, sub_dn48;
        std::vector<double> h_setp48;

        /* Interleaved iterations across all 5 modes (eliminates GPU boost-clock drift;
         * every mode decodes the exact same 48 real-record layers in every iteration). */
        for (int it = 0; it < ITERS + 4; it++) {
            /* 3a. Standard direct-launch (48x wnr4_cuda_launch_recs) */
            {
                CK(cudaStreamSynchronize(stream));
                double t0 = now_ms();
                CK(cudaEventRecord(e0, stream));
                for (uint32_t L = 0; L < LAYERS; L++) {
                    CK(wnr4_cuda_launch_recs(tab, bg, layer_irecs[L], W, derr, stream));
                }
                CK(cudaEventRecord(e1, stream));
                double t_sub = (now_ms() - t0) * 1e3;
                CK(cudaStreamSynchronize(stream));
                double hms = now_ms() - t0;
                float gms = 0.0f;
                CK(cudaEventElapsedTime(&gms, e0, e1));
                if (it >= 4) { h_std.push_back(hms); g_std.push_back((double)gms); sub_std.push_back(t_sub); }
            }

            /* 3b. CUDA Graph 48x 1-node static replay (same 48 layers) */
            {
                CK(cudaStreamSynchronize(stream));
                double t0 = now_ms();
                CK(cudaEventRecord(e0, stream));
                for (uint32_t L = 0; L < LAYERS; L++) {
                    CK(cudaGraphLaunch(ge1_vec[L], stream));
                }
                CK(cudaEventRecord(e1, stream));
                double t_sub = (now_ms() - t0) * 1e3;
                CK(cudaStreamSynchronize(stream));
                double hms = now_ms() - t0;
                float gms = 0.0f;
                CK(cudaEventElapsedTime(&gms, e0, e1));
                if (it >= 4) { h_st1.push_back(hms); g_st1.push_back((double)gms); sub_st1.push_back(t_sub); }
            }

            /* 3c. CUDA Graph 1x 48-node static replay (entire 48-layer burst in 1 launch!) */
            {
                CK(cudaStreamSynchronize(stream));
                double t0 = now_ms();
                CK(cudaEventRecord(e0, stream));
                CK(cudaGraphLaunch(ge48, stream));
                CK(cudaEventRecord(e1, stream));
                double t_sub = (now_ms() - t0) * 1e3;
                CK(cudaStreamSynchronize(stream));
                double hms = now_ms() - t0;
                float gms = 0.0f;
                CK(cudaEventElapsedTime(&gms, e0, e1));
                if (it >= 4) { h_st48.push_back(hms); g_st48.push_back((double)gms); sub_st48.push_back(t_sub); }
            }

            /* 3d. CUDA Graph 48x dynamic SetParams + Launch on 1-node graph */
            {
                CK(cudaStreamSynchronize(stream));
                double t0 = now_ms();
                CK(cudaEventRecord(e0, stream));
                for (uint32_t L = 0; L < LAYERS; L++) {
                    void *args[4] = {&bg, &layer_irecs[L], &tab, &derr};
                    kp1.kernelParams = args;
                    CK(cudaGraphExecKernelNodeSetParams(ge1_dyn, kn1, &kp1));
                    CK(cudaGraphLaunch(ge1_dyn, stream));
                }
                CK(cudaEventRecord(e1, stream));
                double t_sub = (now_ms() - t0) * 1e3;
                CK(cudaStreamSynchronize(stream));
                double hms = now_ms() - t0;
                float gms = 0.0f;
                CK(cudaEventElapsedTime(&gms, e0, e1));
                if (it >= 4) { h_dn1.push_back(hms); g_dn1.push_back((double)gms); sub_dn1.push_back(t_sub); }
            }

            /* 3e. CUDA Graph 48-node dynamic SetParams (all 48 layers) + 1x cudaGraphLaunch */
            {
                CK(cudaStreamSynchronize(stream));
                double t0 = now_ms();
                for (uint32_t L = 0; L < LAYERS; L++) {
                    void *args[4] = {&bg, &layer_irecs[L], &tab, &derr};
                    kp48[L].kernelParams = args;
                    CK(cudaGraphExecKernelNodeSetParams(ge48, kn48[L], &kp48[L]));
                }
                double t_upd = (now_ms() - t0) * 1e3;
                CK(cudaEventRecord(e0, stream));
                CK(cudaGraphLaunch(ge48, stream));
                CK(cudaEventRecord(e1, stream));
                double t_sub = (now_ms() - t0) * 1e3;
                CK(cudaStreamSynchronize(stream));
                double hms = now_ms() - t0;
                float gms = 0.0f;
                CK(cudaEventElapsedTime(&gms, e0, e1));
                if (it >= 4) {
                    h_dn48.push_back(hms);
                    g_dn48.push_back((double)gms);
                    sub_dn48.push_back(t_sub);
                    h_setp48.push_back(t_upd);
                }
            }
        }

        check_no_errors(b);

        const double total_mb = (double)raw * (double)b * (double)LAYERS / 1e6;
        const double ms_std = median_val(h_std), gms_std = median_val(g_std), s_std = median_val(sub_std);
        const double ms_st1 = median_val(h_st1), gms_st1 = median_val(g_st1), s_st1 = median_val(sub_st1);
        const double ms_st48 = median_val(h_st48), gms_st48 = median_val(g_st48), s_st48 = median_val(sub_st48);
        const double ms_dn1 = median_val(h_dn1), gms_dn1 = median_val(g_dn1), s_dn1 = median_val(sub_dn1);
        const double ms_dn48 = median_val(h_dn48), gms_dn48 = median_val(g_dn48), s_dn48 = median_val(sub_dn48);
        const double us_setp = median_val(h_setp48);

        printf("\n  [48-layer burst b=%u (W=%u, %.1f MB decoded, 48-node capture+inst=%.1f us)]\n",
               b, W, total_mb, cap48_us);
        printf("    Standard direct (48x launch)    : host %6.3f ms (%5.1f us/L, %6.1f GB/s) | gpu %6.3f ms | cpu_submit %6.1f us | 1.000x\n",
               ms_std, ms_std * 1e3 / LAYERS, total_mb / ms_std, gms_std, s_std);
        printf("    Graph static    (48x 1-node)    : host %6.3f ms (%5.1f us/L, %6.1f GB/s) | gpu %6.3f ms | cpu_submit %6.1f us | %.3fx\n",
               ms_st1, ms_st1 * 1e3 / LAYERS, total_mb / ms_st1, gms_st1, s_st1, ms_std / ms_st1);
        printf("    Graph static    (1x 48-node)    : host %6.3f ms (%5.1f us/L, %6.1f GB/s) | gpu %6.3f ms | cpu_submit %6.1f us | %.3fx\n",
               ms_st48, ms_st48 * 1e3 / LAYERS, total_mb / ms_st48, gms_st48, s_st48, ms_std / ms_st48);
        printf("    Graph dynamic   (48x upd+1node) : host %6.3f ms (%5.1f us/L, %6.1f GB/s) | gpu %6.3f ms | cpu_submit %6.1f us | %.3fx\n",
               ms_dn1, ms_dn1 * 1e3 / LAYERS, total_mb / ms_dn1, gms_dn1, s_dn1, ms_std / ms_dn1);
        printf("    Graph dynamic   (48upd+1x48node): host %6.3f ms (%5.1f us/L, %6.1f GB/s) | gpu %6.3f ms | cpu_submit %6.1f us | %.3fx (SetParams=%.1f us = %.2f us/L)\n",
               ms_dn48, ms_dn48 * 1e3 / LAYERS, total_mb / ms_dn48, gms_dn48, s_dn48, ms_std / ms_dn48,
               us_setp, us_setp / LAYERS);

        for (uint32_t L = 0; L < LAYERS; L++) {
            CK(cudaGraphExecDestroy(ge1_vec[L]));
            CK(cudaGraphDestroy(g1_vec[L]));
        }
        CK(cudaGraphExecDestroy(ge1_dyn));
        CK(cudaGraphDestroy(g1_dyn));
        CK(cudaGraphExecDestroy(ge48));
        CK(cudaGraphDestroy(g48));
    }

    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(dflush));
    CK(cudaFree(derr));
    CK(cudaFree(dw_buf));
    CK(cudaFree(ds_buf));
    CK(cudaFree(drec));
    CK(cudaFree(dtab));

    printf("\nALL OK\n");
    return 0;
}
