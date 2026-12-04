/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* Optional Windows WEX helper DLL. Pooled workspaces with private CUDA streams
 * keep cold-load reconstruction separate from inference streams.
 * A failed decode never changes the caller's compressed slab, and never writes
 * the caller's destination.
 *
 * ABI 1 (wex_cuda_helper_abi) is unchanged: wex_cuda_decode_to_host.
 * wex_cuda_helper_features() lists optional additions, resolved by name:
 *   WEX_CUDA_FEATURE_DEVICE   wex_cuda_decode_to_device: reconstruct straight
 *                             into caller-owned device buffers (no GPU->RAM trip)
 *   WEX_CUDA_FEATURE_REGISTER wex_cuda_host_register / _unregister for the
 *                             caller's staging buffers
 *   WEX_CUDA_FEATURE_NR2      wex_cuda_register_model; then wex_cuda_decode_to_host
 *                             and wex_cuda_decode_to_device also accept WNR2
 *                             records (entry->flags == WEX_ENTRY_NEURAL_RANS2)
 *   WEX_CUDA_FEATURE_BATCH    wex_cuda_decode_batch_to_device: a layer's WNR2 misses
 *                             in one call, pipelined over lanes, one host wait
 *   WEX_CUDA_FEATURE_NR3      the three decode entry points also accept WNR3
 *                             records (entry->flags == WEX_ENTRY_NEURAL_RANS3, same
 *                             model registry); a record failing its integrity check
 *                             (hash, ceil, canonical zero) returns -1
 *   WEX_CUDA_FEATURE_BATCH_HOST wex_cuda_decode_batch_to_host: the batch pipeline,
 *                             each WNR2/WNR3/WNR4 record decoded into a caller host buffer
 *                             (canonical raw slab), for stores that fill RAM slots
 *   WEX_CUDA_FEATURE_WNR4     wex_cuda_register_wnr4_model; WNR4-MX (codec 8) records
 *   WEX_CUDA_FEATURE_WNR4_I4  wex_cuda_register_wnr4_i4_model /
 *                             wex_cuda_decode_wnr4_i4_batch_to_host (codec 8, kind 3)
 *   WEX_CUDA_FEATURE_BATCH_HOST_SCRATCH wex_cuda_decode_batch_to_host_scratch: batch
 *                             to host into caller scratch buffers (on error dst[i] may be
 *                             overwritten; dst[i] must not overlap any record), single sync
 */
#include "../wex_cuda.cuh"
#include "../third_party/wnr4/wnr4_cuda.cuh"
#include "../third_party/wnr4/wnr4_i4_cuda.cuh"
#include "../third_party/wnr4/wnr4_gg_cuda.cuh"
#ifdef _WIN32
#define WEX_CUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define WEX_CUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif
#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <vector>

struct WexCudaWorkspace {
    unsigned char *host_raw=nullptr,*device_record=nullptr,*device_raw=nullptr;
    uint32_t *host_offsets=nullptr,*device_offsets=nullptr,*host_error=nullptr,*device_error=nullptr,*lut=nullptr;
    cudaStream_t stream=nullptr;
    cudaStream_t aux=nullptr;              /* WNR2: kernels, while `stream` uploads */
    cudaEvent_t head=nullptr,data=nullptr; /* WNR2: record head / whole record on the device */
    cudaEvent_t consumed=nullptr;          /* batch: the kernels no longer read device_record */
    size_t capacity=0,tiles=0,lut_bytes=0;
    int device=-1;
    ~WexCudaWorkspace() { clear(); }
    void clear() {
        if(aux) { cudaStreamSynchronize(aux); cudaStreamDestroy(aux); }
        if(head) cudaEventDestroy(head);
        if(data) cudaEventDestroy(data);
        if(consumed) cudaEventDestroy(consumed);
        aux=nullptr; head=data=consumed=nullptr;
        if(stream) cudaStreamSynchronize(stream);
        if(device_record) cudaFree(device_record);
        if(device_raw) cudaFree(device_raw);
        if(device_offsets) cudaFree(device_offsets);
        if(device_error) cudaFree(device_error);
        if(lut) cudaFree(lut);
        if(host_raw) cudaFreeHost(host_raw);
        if(host_offsets) cudaFreeHost(host_offsets);
        if(host_error) cudaFreeHost(host_error);
        if(stream) cudaStreamDestroy(stream);
        host_raw=device_record=device_raw=nullptr;
        host_offsets=device_offsets=host_error=device_error=lut=nullptr;
        stream=nullptr; capacity=tiles=lut_bytes=0; device=-1;
    }
    /* with_host=false (batch lanes): no page-locked host_raw, they never copy back */
    bool ensure(size_t bytes,size_t tile_count,size_t lookup_bytes,bool with_host=true) {
        int current=-1;
        if(cudaGetDevice(&current)!=cudaSuccess) return false;
        if(device==current && capacity>=bytes && tiles>=tile_count && lut_bytes>=lookup_bytes &&
           (host_raw || !with_host)) return true;
        if(device>=0 && device!=current) { int keep=current; cudaSetDevice(device); clear(); cudaSetDevice(keep); }
        else clear();
        size_t free_bytes,total_bytes;
        if(cudaMemGetInfo(&free_bytes,&total_bytes)!=cudaSuccess ||
           free_bytes<bytes*2u+tile_count*4u+lookup_bytes+8u*1024u*1024u) return false;
#define ALLOC_OK(call) do { if((call)!=cudaSuccess) { clear(); return false; } } while(0)
        ALLOC_OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        if(with_host) ALLOC_OK(cudaMallocHost((void**)&host_raw,bytes));
        ALLOC_OK(cudaMallocHost((void**)&host_offsets,tile_count*4u));
        ALLOC_OK(cudaMallocHost((void**)&host_error,4u));
        ALLOC_OK(cudaMalloc((void**)&device_record,bytes));
        ALLOC_OK(cudaMalloc((void**)&device_raw,bytes));
        ALLOC_OK(cudaMalloc((void**)&device_offsets,tile_count*4u));
        ALLOC_OK(cudaMalloc((void**)&device_error,4u));
        ALLOC_OK(cudaMalloc((void**)&lut,lookup_bytes));
#undef ALLOC_OK
        capacity=bytes; tiles=tile_count; lut_bytes=lookup_bytes; device=current;
        return true;
    }
    /* After ensure(): the second stream and two events of the WNR2 path. */
    bool ensure_nr2() {
        if(aux) return true;
        if(cudaStreamCreateWithFlags(&aux,cudaStreamNonBlocking)!=cudaSuccess) { aux=nullptr; return false; }
        if(cudaEventCreateWithFlags(&head,cudaEventDisableTiming)!=cudaSuccess ||
           cudaEventCreateWithFlags(&data,cudaEventDisableTiming)!=cudaSuccess ||
           cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming)!=cudaSuccess) {
            if(head) cudaEventDestroy(head);
            if(data) cudaEventDestroy(data);
            cudaStreamDestroy(aux); aux=nullptr; head=data=consumed=nullptr;
            return false;
        }
        return true;
    }
};

struct WexCudaWaitOnExit {
    cudaStream_t stream;
    bool completed=false;
    ~WexCudaWaitOnExit() { if(!completed) cudaStreamSynchronize(stream); }
};

/* ---- workspace pools ------------------------------------------------------
 * A call takes a workspace from a pool for its duration and gives it back, so
 * the helper holds as many as there were calls in flight at once, however many
 * threads ever called it. Workspaces kept per thread leaked: the engines' reader
 * teams retire and respawn threads (libgomp, a reader pool per load), and a
 * thread-exit destructor cannot free CUDA memory on Windows (cudaFree there
 * fails with cudaErrorDevicesUnavailable), so every exited thread kept its
 * ~2x record bytes of device memory and page-locked host memory until the
 * device ran out and every later record went to the CPU. A pool and its idle
 * workspaces are never destroyed (CUDA cannot be called while the process
 * unloads). take() prefers a workspace last used on the current device. */
template<class T> struct WexCudaPool {
    std::mutex mutex;
    std::vector<T*> idle;
    T *take() {
        int current=-1;
        if(cudaGetDevice(&current)!=cudaSuccess) { (void)cudaGetLastError(); current=-1; }
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(!idle.empty()) {
                size_t pick=idle.size()-1;
                for(size_t i=idle.size();i-->0;) if(idle[i]->device()==current) { pick=i; break; }
                T *w=idle[pick];
                idle.erase(idle.begin()+(std::ptrdiff_t)pick);
                return w;
            }
        }
        return new(std::nothrow) T();
    }
    void give(T *w) {
        if(!w) return;
        std::lock_guard<std::mutex> lock(mutex);
        try { idle.push_back(w); } catch(...) { delete w; }   /* no room in the list: free it here */
    }
};
template<class T> struct WexCudaLease {
    WexCudaPool<T> &pool;
    T *w;
    explicit WexCudaLease(WexCudaPool<T> &p) : pool(p), w(p.take()) {}
    ~WexCudaLease() { pool.give(w); }
    WexCudaLease(const WexCudaLease &)=delete;
    WexCudaLease &operator=(const WexCudaLease &)=delete;
};
/* a single-record workspace (the to-host and to-device entry points) */
struct WexCudaSingle {
    WexCudaWorkspace workspace;
    int device() const { return workspace.device; }
};

/* ---- WNR2 model registry --------------------------------------------------
 * Process-global: a private host copy of every registered WNM2 blob, keyed by
 * its id (FNV-1a), and its device tables, built on first use per device and
 * kept for the process lifetime (never freed, so a found pointer stays valid). */
#define WEX_CUDA_NR2_MAX_MODELS 16
#define WEX_CUDA_NR2_MAX_DEVICES 64
struct WexCudaNr2Model {
    uint32_t id;
    unsigned char blob[WEX_NR2_MODEL_BYTES];
    std::atomic<unsigned char *> tables[WEX_CUDA_NR2_MAX_DEVICES];
    WexCudaNr2Model() : id(0) { for(int i=0;i<WEX_CUDA_NR2_MAX_DEVICES;i++) tables[i].store(nullptr,std::memory_order_relaxed); }
};
static std::mutex wex_cuda_nr2_mutex;
static WexCudaNr2Model *wex_cuda_nr2_models[WEX_CUDA_NR2_MAX_MODELS];
static std::atomic<int> wex_cuda_nr2_count{0};

static WexCudaNr2Model *wex_cuda_nr2_find_lockfree(uint32_t id) {
    int n=wex_cuda_nr2_count.load(std::memory_order_acquire);
    for(int i=0;i<n;i++) if(wex_cuda_nr2_models[i]->id==id) return wex_cuda_nr2_models[i];
    return nullptr;
}

/* 0 and the device tables of model `id` on the current device `device`,
 * building them on `stream` the first time; 1 if the model is not registered
 * or CUDA fails. */
static int wex_cuda_nr2_tables(uint32_t id,int device,cudaStream_t stream,WexCudaNr2Tables *tables) {
    if(device<0 || device>=WEX_CUDA_NR2_MAX_DEVICES) return 1;
    const int buckets=WEX_CUDA_NR2_LOOKUP==0;
    WexCudaNr2Model *model=wex_cuda_nr2_find_lockfree(id);
    if(!model) return 1;
    unsigned char *base=model->tables[device].load(std::memory_order_acquire);
    if(base) { wex_cuda_nr2_table_view(base,buckets,tables); return 0; }
    std::lock_guard<std::mutex> lock(wex_cuda_nr2_mutex);
    base=model->tables[device].load(std::memory_order_relaxed);
    if(!base) {
        if(cudaMalloc((void**)&base,wex_cuda_nr2_table_bytes(buckets))!=cudaSuccess) { (void)cudaGetLastError(); return 1; }
        WexCudaNr2Tables built;
        if(cudaMemcpyAsync(base,model->blob,WEX_NR2_MODEL_BYTES,cudaMemcpyHostToDevice,stream)!=cudaSuccess ||
           wex_cuda_build_nr2_tables(base,buckets,stream,&built)!=cudaSuccess ||
           cudaStreamSynchronize(stream)!=cudaSuccess) {
            (void)cudaGetLastError(); cudaStreamSynchronize(stream); cudaFree(base); (void)cudaGetLastError();
            return 1;
        }
        model->tables[device].store(base,std::memory_order_release);
    }
    wex_cuda_nr2_table_view(base,buckets,tables);
    return 0;
}

static int wex_cuda_nr2_registered(uint32_t id) {
    return wex_cuda_nr2_find_lockfree(id)!=nullptr;
}

/* Register a WNM2 model blob (validated with wex_nr2_model_open; the helper
 * keeps its own copy). 0 when registered, or already registered with the same
 * bytes; -1 for an invalid blob or another blob with the same id; 1 when the
 * table (16 models) is full or memory is short. */
WEX_CUDA_EXPORT int wex_cuda_register_model(const unsigned char *blob,size_t bytes) {
    WexNr2Model probe;
    if(wex_nr2_model_open(blob,bytes,&probe)) return -1;
    std::lock_guard<std::mutex> lock(wex_cuda_nr2_mutex);
    if(WexCudaNr2Model *known=wex_cuda_nr2_find_lockfree(probe.id))
        return std::memcmp(known->blob,blob,WEX_NR2_MODEL_BYTES) ? -1 : 0;
    int cnt=wex_cuda_nr2_count.load(std::memory_order_relaxed);
    if(cnt>=WEX_CUDA_NR2_MAX_MODELS) return 1;
    WexCudaNr2Model *model=new(std::nothrow) WexCudaNr2Model();
    if(!model) return 1;
    model->id=probe.id;
    std::memcpy(model->blob,blob,WEX_NR2_MODEL_BYTES);
    wex_cuda_nr2_models[cnt]=model;
    wex_cuda_nr2_count.store(cnt+1,std::memory_order_release);
    return 0;
}

/* ---- WNR4 (codec 8, kind MX / NV) model registry and decode -------------- */
struct WexCudaWnr4Model {
    Wnr4Model host;
    std::atomic<unsigned char *> dev[WEX_CUDA_NR2_MAX_DEVICES];
    Wnr4CudaTables tab[WEX_CUDA_NR2_MAX_DEVICES]={};
    WexCudaWnr4Model() : host{} { for(int i=0;i<WEX_CUDA_NR2_MAX_DEVICES;i++) dev[i].store(nullptr,std::memory_order_relaxed); }
};
static std::mutex wex_cuda_wnr4_mutex;
static WexCudaWnr4Model *wex_cuda_wnr4_models[WEX_CUDA_NR2_MAX_MODELS];
static std::atomic<int> wex_cuda_wnr4_count{0};

WEX_CUDA_EXPORT int wex_cuda_register_wnr4_model(const unsigned char *blob,size_t bytes) {
    Wnr4Model probe;
    if(!blob || wnr4_model_open(blob,bytes,&probe)) return -1;
    if(probe.kind!=WNR4_KIND_MX && probe.kind!=WNR4_KIND_NV) { wnr4_model_free(&probe); return -1; }
    std::lock_guard<std::mutex> lock(wex_cuda_wnr4_mutex);
    int cnt=wex_cuda_wnr4_count.load(std::memory_order_relaxed);
    for(int i=0;i<cnt;i++)
        if(wex_cuda_wnr4_models[i]->host.id==probe.id) { wnr4_model_free(&probe); return 0; }
    if(cnt>=WEX_CUDA_NR2_MAX_MODELS) { wnr4_model_free(&probe); return 1; }
    WexCudaWnr4Model *m=new(std::nothrow) WexCudaWnr4Model();
    if(!m) { wnr4_model_free(&probe); return 1; }
    m->host=probe;
    wex_cuda_wnr4_models[cnt]=m;
    wex_cuda_wnr4_count.store(cnt+1,std::memory_order_release);
    return 0;
}

static bool wex_cuda_wnr4_has_model(uint32_t id) {
    int cnt=wex_cuda_wnr4_count.load(std::memory_order_acquire);
    for(int i=0;i<cnt;i++) if(wex_cuda_wnr4_models[i]->host.id==id) return true;
    return false;
}

static inline bool wex_cuda_is_pinned(const void *ptr) {
    cudaPointerAttributes attr={};
    if(cudaPointerGetAttributes(&attr,ptr)!=cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attr.type==cudaMemoryTypeHost;
}

static int wex_cuda_wnr4_tables(uint32_t id,int device,const Wnr4Model **host_out,const Wnr4CudaTables **tab_out) {
    if(device<0 || device>=WEX_CUDA_NR2_MAX_DEVICES) return 1;
    int cnt=wex_cuda_wnr4_count.load(std::memory_order_acquire);
    WexCudaWnr4Model *m=nullptr;
    for(int i=0;i<cnt;i++)
        if(wex_cuda_wnr4_models[i]->host.id==id) { m=wex_cuda_wnr4_models[i]; break; }
    if(!m) return 1;
    if(m->dev[device].load(std::memory_order_acquire)) {
        *host_out=&m->host; *tab_out=&m->tab[device];
        return 0;
    }
    std::lock_guard<std::mutex> lock(wex_cuda_wnr4_mutex);
    if(!m->dev[device].load(std::memory_order_relaxed)) {
        std::vector<unsigned char> img(wnr4_cuda_table_bytes(&m->host));
        wnr4_cuda_table_image(&m->host,img.data());
        unsigned char *dp=nullptr;
        if(cudaSetDevice(device)!=cudaSuccess || cudaMalloc(&dp,img.size())!=cudaSuccess ||
           cudaMemcpy(dp,img.data(),img.size(),cudaMemcpyHostToDevice)!=cudaSuccess) {
            (void)cudaGetLastError();
            if(dp) cudaFree(dp);
            return 1;
        }
        wnr4_cuda_tables_view(&m->host,dp,&m->tab[device]);
        m->dev[device].store(dp,std::memory_order_release);
    }
    *host_out=&m->host;
    *tab_out=&m->tab[device];
    return 0;
}

static int wex_cuda_wnr4_geo(const WexEntry *entry,uint32_t kind,Wnr4Geo *g) {
    uint32_t scount[3],scols[3];
    for(int m=0;m<3;m++) {
        scount[m]=(uint32_t)entry->scale_shapes[m][0]*entry->scale_shapes[m][1];
        scols[m]=entry->scale_shapes[m][1];
    }
    return wnr4_geo(g,kind,scount,scols,entry->scale_offsets,entry->weight_offsets);
}

static bool wex_cuda_graph_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char *e = std::getenv("COLI_WEX_CUDAGRAPH");
        cached = (e && *e) ? (std::atoi(e) != 0 ? 1 : 0) : 1;
    }
    return cached != 0;
}

struct WexCudaWnr4GraphSlot {
    uint32_t kind = 0, pb = 0, W = 0, is_ptr = 0;
    bool valid = false;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphNode_t knode = nullptr;
    cudaKernelNodeParams kparams = {};
    void destroy() {
        if (exec) { (void)cudaGraphExecDestroy(exec); exec = nullptr; }
        if (graph) { (void)cudaGraphDestroy(graph); graph = nullptr; }
        knode = nullptr;
        valid = false;
    }
};

static constexpr int WEX_CUDA_GRAPH_SLOTS = 8;

struct WexCudaWnr4Lane {
    Wnr4CudaDirectRec *ddir=nullptr,*hdir=nullptr; size_t ddir_cap=0,hdir_cap=0;
    Wnr4CudaJob *djob=nullptr,*hjob=nullptr; size_t djob_cap=0,hjob_cap=0;
    Wnr4CudaRec *dinfo=nullptr,*hinfo=nullptr; size_t dinfo_cap=0,hinfo_cap=0;
    uint32_t *derr=nullptr,*herr=nullptr; size_t derr_cap=0,herr_cap=0;
    bool err_dirty=true;
    cudaStream_t stream=nullptr;
    cudaStream_t cap_stream=nullptr;
    WexCudaWnr4GraphSlot graphs[WEX_CUDA_GRAPH_SLOTS];
    int graph_next=0;
    bool graph_disabled=false;
    std::vector<Wnr4CudaDirectRec> drecs;
    std::vector<Wnr4CudaJob> by_m[3];
    void clear() {
        if(stream) cudaStreamSynchronize(stream);
        for(int g=0;g<WEX_CUDA_GRAPH_SLOTS;g++) graphs[g].destroy();
        graph_next=0;
        graph_disabled=false;
        if(cap_stream) { cudaStreamDestroy(cap_stream); cap_stream=nullptr; }
        if(ddir) cudaFree(ddir); if(hdir) cudaFreeHost(hdir);
        if(djob) cudaFree(djob); if(dinfo) cudaFree(dinfo); if(derr) cudaFree(derr);
        if(hjob) cudaFreeHost(hjob); if(hinfo) cudaFreeHost(hinfo); if(herr) cudaFreeHost(herr);
        if(stream) cudaStreamDestroy(stream);
        ddir=hdir=nullptr; djob=hjob=nullptr; dinfo=hinfo=nullptr; derr=herr=nullptr; stream=nullptr;
        ddir_cap=hdir_cap=djob_cap=hjob_cap=dinfo_cap=hinfo_cap=derr_cap=herr_cap=0;
        err_dirty=true;
    }
};

/* Launch WNR4-MX/NV v2 uniform-G decode kernel via cached CUDA Graph with dynamic
 * cudaGraphExecKernelNodeSetParams (zero recapture across records/slots/grid sizes).
 * Falls back cleanly to direct launch on any capture/update error or if COLI_WEX_CUDAGRAPH=0. */
static cudaError_t wex_cuda_launch_recs_graph(WexCudaWnr4Lane &L,const Wnr4CudaTables &tables,
                                              const Wnr4CudaBatchGeo &bg,const Wnr4InlineRecs *irecs,
                                              const Wnr4CudaDirectRec *ddir,uint32_t W) {
    const uint32_t is_ptr = irecs ? 0u : 1u;
    if(!bg.mat_blocks[3]) return cudaSuccess;
    if(!wex_cuda_graph_enabled() || L.graph_disabled) {
        return irecs ? wnr4_cuda_launch_recs(tables,bg,*irecs,W,L.derr,L.stream)
                     : wnr4_cuda_launch_recs_ptr(tables,bg,ddir,W,L.derr,L.stream);
    }
    WexCudaWnr4GraphSlot *slot = nullptr;
    for(int g=0;g<WEX_CUDA_GRAPH_SLOTS;g++) {
        if(L.graphs[g].valid && L.graphs[g].kind==tables.kind && L.graphs[g].pb==tables.pb &&
           L.graphs[g].W==W && L.graphs[g].is_ptr==is_ptr) {
            slot = &L.graphs[g];
            break;
        }
    }
    if(!slot) {
        if(!L.cap_stream) {
            if(cudaStreamCreateWithFlags(&L.cap_stream,cudaStreamNonBlocking)!=cudaSuccess) {
                (void)cudaGetLastError(); L.cap_stream=nullptr; L.graph_disabled=true;
                return irecs ? wnr4_cuda_launch_recs(tables,bg,*irecs,W,L.derr,L.stream)
                             : wnr4_cuda_launch_recs_ptr(tables,bg,ddir,W,L.derr,L.stream);
            }
        }
        WexCudaWnr4GraphSlot &dst = L.graphs[L.graph_next % WEX_CUDA_GRAPH_SLOTS];
        L.graph_next++;
        dst.destroy();
        cudaGraph_t cap_g = nullptr;
        cudaError_t cerr = cudaStreamBeginCapture(L.cap_stream,cudaStreamCaptureModeThreadLocal);
        if(cerr==cudaSuccess) {
            cerr = irecs ? wnr4_cuda_launch_recs(tables,bg,*irecs,W,L.derr,L.cap_stream)
                         : wnr4_cuda_launch_recs_ptr(tables,bg,ddir,W,L.derr,L.cap_stream);
            cudaError_t eerr = cudaStreamEndCapture(L.cap_stream,&cap_g);
            if(cerr==cudaSuccess) cerr = eerr;
        }
        cudaGraphNode_t kn = nullptr;
        cudaKernelNodeParams kp = {};
        if(cerr==cudaSuccess && cap_g) {
            size_t nnodes = 0;
            cerr = cudaGraphGetNodes(cap_g,nullptr,&nnodes);
            if(cerr==cudaSuccess && nnodes>=1u && nnodes<=8u) {
                cudaGraphNode_t nodes[8];
                cerr = cudaGraphGetNodes(cap_g,nodes,&nnodes);
                if(cerr==cudaSuccess) {
                    int kcount = 0;
                    for(size_t i=0;i<nnodes;i++) {
                        cudaGraphNodeType nt = cudaGraphNodeTypeEmpty;
                        if(cudaGraphNodeGetType(nodes[i],&nt)==cudaSuccess && nt==cudaGraphNodeTypeKernel) {
                            kn = nodes[i];
                            kcount++;
                        }
                    }
                    if(kcount!=1 || cudaGraphKernelNodeGetParams(kn,&kp)!=cudaSuccess) cerr = cudaErrorUnknown;
                }
            } else {
                cerr = cudaErrorUnknown;
            }
        }
        cudaGraphExec_t exec = nullptr;
        if(cerr==cudaSuccess) {
#if CUDART_VERSION >= 11040
            cerr = cudaGraphInstantiateWithFlags(&exec,cap_g,0);
#else
            cerr = cudaGraphInstantiate(&exec,cap_g,nullptr,nullptr,0);
#endif
        }
        if(cerr!=cudaSuccess || !exec) {
            if(exec) (void)cudaGraphExecDestroy(exec);
            if(cap_g) (void)cudaGraphDestroy(cap_g);
            (void)cudaGetLastError();
            L.graph_disabled = true;
            return irecs ? wnr4_cuda_launch_recs(tables,bg,*irecs,W,L.derr,L.stream)
                         : wnr4_cuda_launch_recs_ptr(tables,bg,ddir,W,L.derr,L.stream);
        }
        dst.kind = tables.kind; dst.pb = tables.pb; dst.W = W; dst.is_ptr = is_ptr;
        dst.graph = cap_g; dst.exec = exec; dst.knode = kn; dst.kparams = kp;
        dst.valid = true;
        return cudaGraphLaunch(dst.exec,L.stream);
    }
    Wnr4CudaBatchGeo bg_arg = bg;
    Wnr4CudaTables tab_arg = tables;
    uint32_t *derr_arg = L.derr;
    Wnr4InlineRecs irecs_arg;
    const Wnr4CudaDirectRec *ddir_arg = ddir;
    void *args[4];
    args[0] = &bg_arg;
    if(irecs) { irecs_arg = *irecs; args[1] = &irecs_arg; }
    else      { args[1] = &ddir_arg; }
    args[2] = &tab_arg;
    args[3] = &derr_arg;
    cudaKernelNodeParams kp = slot->kparams;
    kp.gridDim = dim3(bg.mat_blocks[3],1u,1u);
    kp.kernelParams = args;
    cudaError_t uerr = cudaGraphExecKernelNodeSetParams(slot->exec,slot->knode,&kp);
    if(uerr!=cudaSuccess) {
        (void)cudaGetLastError();
        slot->destroy();
        L.graph_disabled = true;
        return irecs ? wnr4_cuda_launch_recs(tables,bg,*irecs,W,L.derr,L.stream)
                     : wnr4_cuda_launch_recs_ptr(tables,bg,ddir,W,L.derr,L.stream);
    }
    return cudaGraphLaunch(slot->exec,L.stream);
}

struct WexCudaWnr4Buf {
    unsigned char *hrec=nullptr,*drec=nullptr,*draw=nullptr,*hraw=nullptr;
    size_t hrec_cap=0,drec_cap=0,draw_cap=0,hraw_cap=0;
    WexCudaWnr4Lane lanes[2];
    int dev_id=-1;
    std::vector<size_t> rec_at,raw_at;
    std::vector<uint64_t> raws;
    std::vector<Wnr4Geo> geos;
    std::vector<Wnr4Record> parsed;
    std::vector<int> valid;
    std::vector<int> lane_recs[2];
    int device() const { return dev_id; }
    ~WexCudaWnr4Buf() { clear(); }
    void clear() {
        lanes[0].clear(); lanes[1].clear();
        if(hrec) cudaFreeHost(hrec); if(drec) cudaFree(drec);
        if(draw) cudaFree(draw); if(hraw) cudaFreeHost(hraw);
        hrec=drec=draw=hraw=nullptr;
        hrec_cap=drec_cap=draw_cap=hraw_cap=0;
        dev_id=-1;
    }
    template<typename T> static bool grow_dev(T *&p,size_t &cap,size_t n,size_t grow_to=0) {
        if(n<=cap) return true;
        size_t alloc_n=grow_to>n ? grow_to : n;
        if(p) cudaFree(p); p=nullptr; cap=0;
        if(cudaMalloc((void**)&p,alloc_n*sizeof(T))!=cudaSuccess) {
            (void)cudaGetLastError();
            if(alloc_n==n || cudaMalloc((void**)&p,n*sizeof(T))!=cudaSuccess) { (void)cudaGetLastError(); return false; }
            alloc_n=n;
        }
        cap=alloc_n; return true;
    }
    template<typename T> static bool grow_host(T *&p,size_t &cap,size_t n,size_t grow_to=0) {
        if(n<=cap) return true;
        size_t alloc_n=grow_to>n ? grow_to : n;
        if(p) cudaFreeHost(p); p=nullptr; cap=0;
        if(cudaMallocHost((void**)&p,alloc_n*sizeof(T))!=cudaSuccess) {
            (void)cudaGetLastError();
            if(alloc_n==n || cudaMallocHost((void**)&p,n*sizeof(T))!=cudaSuccess) { (void)cudaGetLastError(); return false; }
            alloc_n=n;
        }
        cap=alloc_n; return true;
    }
    bool ensure_recs(int dev,size_t rec_bytes,size_t raw_bytes,size_t nrecs,int nlanes,const size_t lane_n[2],
                     bool need_hrec,bool need_hraw) {
        if(dev_id>=0 && dev_id!=dev) { int keep=-1; cudaGetDevice(&keep); cudaSetDevice(dev_id); clear(); if(keep>=0) cudaSetDevice(keep); }
        dev_id=dev;
        for(int l=0;l<nlanes;l++) {
            if(!lanes[l].stream && cudaStreamCreateWithFlags(&lanes[l].stream,cudaStreamNonBlocking)!=cudaSuccess) {
                (void)cudaGetLastError(); lanes[l].stream=nullptr; return false;
            }
        }
        /* When batching (nrecs > 1), pre-size to an 8-record wave to avoid repeated
         * cudaFree/cudaMalloc stalls as batch sizes climb from 2 -> 4 -> 8. */
        size_t rec_grow=(nrecs>1 && nrecs<8) ? (rec_bytes/nrecs+4096u)*8u : rec_bytes;
        size_t raw_grow=(raw_bytes && nrecs>1 && nrecs<8) ? (raw_bytes/nrecs+4096u)*8u : raw_bytes;
        if(!grow_dev(drec,drec_cap,rec_bytes,rec_grow) ||
           (need_hrec && !grow_host(hrec,hrec_cap,rec_bytes,rec_grow)) ||
           (raw_bytes && !grow_dev(draw,draw_cap,raw_bytes,raw_grow)) ||
           (need_hraw && raw_bytes && !grow_host(hraw,hraw_cap,raw_bytes,raw_grow)))
            return false;
        for(int l=0;l<nlanes;l++) {
            size_t ln=lane_n[l] ? lane_n[l] : 1u;
            size_t ln_grow=(nrecs>1 && ln<8u) ? 8u : ln;
            WexCudaWnr4Lane &L=lanes[l];
            if(ln>L.derr_cap) L.err_dirty=true;
            if(!grow_dev(L.derr,L.derr_cap,ln,ln_grow) || !grow_host(L.herr,L.herr_cap,ln,ln_grow))
                return false;
        }
        return true;
    }
    bool ensure_jobs(int l,size_t ln,size_t njobs,bool batched) {
        WexCudaWnr4Lane &L=lanes[l];
        size_t ln_grow=(batched && ln<8u) ? 8u : ln;
        size_t base_grow=(batched && njobs<4096u) ? 4096u : njobs;
        size_t jgrow=L.djob_cap ? (njobs>L.djob_cap*2u ? njobs : L.djob_cap*2u) : base_grow;
        return grow_dev(L.dinfo,L.dinfo_cap,ln,ln_grow) && grow_host(L.hinfo,L.hinfo_cap,ln,ln_grow) &&
               grow_dev(L.djob,L.djob_cap,njobs,jgrow) && grow_host(L.hjob,L.hjob_cap,njobs,jgrow);
    }
};
static WexCudaPool<WexCudaWnr4Buf> &wex_cuda_wnr4_pool() { static auto *pool=new WexCudaPool<WexCudaWnr4Buf>(); return *pool; }

static int wex_cuda_wnr4_batch(int n,const WexEntry *const *entries,const unsigned char *const *records,int device,
    unsigned char *const *dst_scale,unsigned char *const *dst_weight,unsigned char *const *dst_host,int *status,
    bool scratch_dst=false) {
    if(n<=0) return 0;
    if(!entries || !records || !(dst_host || (dst_scale && dst_weight)) || !status) return n;
    if(cudaSetDevice(device)!=cudaSuccess) { (void)cudaGetLastError(); for(int i=0;i<n;i++) status[i]=1; return n; }
    WexCudaLease<WexCudaWnr4Buf> lease(wex_cuda_wnr4_pool());
    if(!lease.w) { for(int i=0;i<n;i++) status[i]=1; return n; }
    WexCudaWnr4Buf &b=*lease.w;
    b.rec_at.assign((size_t)n,0); b.raw_at.assign((size_t)n,0);
    b.raws.assign((size_t)n,0); b.valid.assign((size_t)n,0);
    b.geos.resize((size_t)n); b.parsed.resize((size_t)n);
    uint32_t model_id=0;
    for(int i=0;i<n;i++) {
        status[i]=-1;
        const WexEntry *e=entries[i];
        uint64_t raw=0,aligned=0;
        if(!e || !records[i] || !wex_entry_is_wnr4(e) || wex_entry_raw_sizes(e,&raw,&aligned) ||
           e->total_bytes>=aligned || e->total_bytes<WNR4_HEADER_BYTES) continue;
        if(!dst_host) {
            bool ok=true;
            for(int m=0;m<3;m++) if(!dst_scale[3*i+m] || !dst_weight[3*i+m] || ((uintptr_t)dst_weight[3*i+m]&15u)) ok=false;
            if(!ok) continue;
        } else {
            if(!dst_host[i]) continue;
            bool ok=true;
            for(int m=0;m<3;m++) if(e->weight_offsets[m]&15u) ok=false;
            if(!ok) continue;
        }
        /* Validate magic and non-zero model_id before adopting model_id so a corrupt record
         * never poisons the rest of the batch or misreports -1 as 1. */
        if(wex_read_u32_le(records[i])!=WNR4_MAGIC) continue;
        uint32_t mid=wex_read_u32_le(records[i]+4u);
        if(!mid) continue;
        if(!wex_cuda_wnr4_has_model(mid) || (model_id && model_id!=mid)) { status[i]=1; continue; }
        model_id=mid;
        b.raws[(size_t)i]=raw;
        b.valid[(size_t)i]=1;
    }
    auto failures=[&] { int bad=0; for(int i=0;i<n;i++) bad+=status[i]!=0; return bad; };
    if(!model_id) return failures();
    const Wnr4Model *hmodel=nullptr; const Wnr4CudaTables *tables=nullptr;
    if(wex_cuda_wnr4_tables(model_id,device,&hmodel,&tables)) {
        for(int i=0;i<n;i++) if(b.valid[(size_t)i]) status[i]=1;
        return failures();
    }
    /* Parse & validate geometry/headers/tile offsets up front (exact parity with wnr4_cuda_plan). */
    int valid_count=0;
    for(int i=0;i<n;i++) {
        if(!b.valid[(size_t)i]) continue;
        const WexEntry *e=entries[i];
        Wnr4Geo &geo=b.geos[(size_t)i];
        Wnr4Record &r=b.parsed[(size_t)i];
        if(wex_cuda_wnr4_geo(e,hmodel->kind,&geo) ||
           wnr4_parse(records[i],e->total_bytes,&geo,&r) || r.model_id!=hmodel->id) {
            b.valid[(size_t)i]=0;
            status[i]=-1;
            continue;
        }
        status[i]=2;
        valid_count++;
    }
    if(!valid_count) return failures();
    /* 2-stream ping-pong overlap when >= 4 valid records (warm-start / prefill waves, >= 2 recs/lane):
     * for 1..3 records (typical decode misses), one W=4/8/16 kernel + one sync beats splitting into
     * two smaller kernels + two syncs. */
    const int nlanes=valid_count>=4 ? 2 : 1;
    const int half=nlanes==2 ? valid_count/2 : valid_count;
    b.lane_recs[0].clear(); b.lane_recs[1].clear();
    for(int i=0,seen=0;i<n;i++) {
        if(!b.valid[(size_t)i]) continue;
        b.lane_recs[seen<half ? 0 : 1].push_back(i);
        seen++;
    }
    /* Compute contiguous per-lane slices in drec/draw and detect pinned vs pageable caller memory. */
    size_t rec_bytes=0,raw_bytes=0;
    size_t lane_rec_off[2]={0,0},lane_rec_bytes[2]={0,0};
    size_t lane_raw_off[2]={0,0},lane_raw_bytes[2]={0,0};
    bool lane_rec_contig[2]={false,false},lane_rec_pinned[2]={false,false},lane_dst_pinned[2]={false,false};
    bool need_hrec=false,need_hraw=false;
    const size_t lane_n[2]={b.lane_recs[0].size(),b.lane_recs[1].size()};
    for(int l=0;l<nlanes;l++) {
        const std::vector<int> &idxs=b.lane_recs[l];
        lane_rec_off[l]=rec_bytes;
        lane_raw_off[l]=raw_bytes;
        bool contig=!idxs.empty();
        for(size_t j=0;j<idxs.size();j++) {
            const int i=idxs[j];
            const WexEntry *e=entries[i];
            if(j>0) {
                const int prev=idxs[j-1];
                if(records[i]!=records[prev]+entries[prev]->total_bytes) contig=false;
            }
            /* wnr4_parse guarantees total_bytes is a multiple of 4096 (already 256-byte aligned). */
            b.rec_at[(size_t)i]=rec_bytes; rec_bytes+=(size_t)e->total_bytes;
            b.raw_at[(size_t)i]=raw_bytes;
            if(dst_host) raw_bytes+=((size_t)b.raws[(size_t)i]+255u)&~(size_t)255u;
        }
        lane_rec_bytes[l]=rec_bytes-lane_rec_off[l];
        lane_raw_bytes[l]=raw_bytes-lane_raw_off[l];
        lane_rec_contig[l]=contig;
        /* One pointer-attribute probe per lane avoids O(n) WDDM driver overhead (~2 us/call)
         * while remaining safe for any mixed batch (contiguous DMA falls back to per-record on
         * cudaErrorInvalidValue, and per-record cudaMemcpyAsync accepts both pinned and pageable). */
        lane_rec_pinned[l]=!idxs.empty() && wex_cuda_is_pinned(records[idxs[0]]);
        if(!lane_rec_pinned[l]) {
            /* Single small pageable record: CUDA's internal chunked staging pipelines better than
             * blocking on a full CPU memcpy before starting DMA. */
            if(nlanes==1 && idxs.size()==1u && lane_rec_bytes[l]<=(4u<<20)) lane_rec_pinned[l]=true;
            else need_hrec=true;
        }
        if(dst_host) {
            lane_dst_pinned[l]=!idxs.empty() && wex_cuda_is_pinned(dst_host[idxs[0]]);
            if(!lane_dst_pinned[l]) {
                if(scratch_dst && nlanes==1 && idxs.size()==1u && lane_raw_bytes[l]<=(4u<<20)) lane_dst_pinned[l]=true;
                else need_hraw=true;
            }
        }
    }
    if(!b.ensure_recs(device,rec_bytes?rec_bytes:256u,raw_bytes,(size_t)valid_count,nlanes,lane_n,need_hrec,need_hraw)) {
        for(int i=0;i<n;i++) if(status[i]==2) status[i]=1;
        return failures();
    }
    cudaError_t lane_err[2]={cudaSuccess,cudaSuccess};
    bool lane_active[2]={false,false};
    /* Phase 1: H2D + uniform-G direct-argument kernel launch (or mixed-G job-list fallback) for all
     * lanes before ANY D2H so lane 1's H2D is never head-of-line blocked behind lane 0's D2H on WDDM. */
    for(int l=0;l<nlanes;l++) {
        WexCudaWnr4Lane &L=b.lanes[l];
        const std::vector<int> &idxs=b.lane_recs[l];
        if(idxs.empty()) continue;
        L.drecs.clear();
        L.drecs.reserve(idxs.size());
        uint32_t batch_G=0,ntiles_rec=0,tile_base[4]={};
        Wnr4Geo batch_geo={};
        bool uniform_G=true;
        for(size_t j=0;j<idxs.size();j++) {
            const int i=idxs[j];
            const WexEntry *e=entries[i];
            const Wnr4Geo &geo=b.geos[(size_t)i];
            const Wnr4Record &r=b.parsed[(size_t)i];
            if(!lane_rec_pinned[l])
                std::memcpy(b.hrec+b.rec_at[(size_t)i],records[i],e->total_bytes);
            if(j==0u) {
                batch_G=r.G; ntiles_rec=r.ntiles; batch_geo=geo;
                for(uint32_t k=0;k<4u;k++) tile_base[k]=r.tile_base[k];
            } else if(r.G!=batch_G ||
                      geo.cells[0]!=batch_geo.cells[0] || geo.cells[1]!=batch_geo.cells[1] || geo.cells[2]!=batch_geo.cells[2] ||
                      geo.scols[0]!=batch_geo.scols[0] || geo.scols[1]!=batch_geo.scols[1] || geo.scols[2]!=batch_geo.scols[2]) {
                uniform_G=false;
            }
            Wnr4CudaDirectRec rec={};
            rec.rec=b.drec+b.rec_at[(size_t)i];
            for(int m=0;m<3;m++) {
                rec.dst_s[m]=dst_host ? (b.draw+b.raw_at[(size_t)i]+e->scale_offsets[m]) : dst_scale[3*i+m];
                rec.dst_w[m]=dst_host ? (b.draw+b.raw_at[(size_t)i]+e->weight_offsets[m]) : dst_weight[3*i+m];
            }
            rec.owner=r.owner;
            rec.flags=r.flags;
            rec.anchors=(uint32_t)r.anchor[0] | ((uint32_t)r.anchor[1]<<8) | ((uint32_t)r.anchor[2]<<16);
            rec.rec_idx=(uint32_t)j;
            rec.data_at=(uint32_t)(r.data-records[i]);
            rec.payload=r.payload;
            L.drecs.push_back(rec);
        }
        cudaError_t err=cudaSuccess;
        if(lane_rec_pinned[l] && lane_rec_contig[l]) {
            err=cudaMemcpyAsync(b.drec+lane_rec_off[l],records[idxs[0]],lane_rec_bytes[l],
                                cudaMemcpyHostToDevice,L.stream);
            if(err==cudaErrorInvalidValue && idxs.size()>1u) {
                /* Adjacent but separate cudaMallocHost/cudaHostRegister allocations cannot be
                 * copied in one spanning DMA: clear the error and fall back to per-record DMA. */
                (void)cudaGetLastError();
                err=cudaSuccess;
                for(size_t j=0;j<idxs.size() && err==cudaSuccess;j++) {
                    const int i=idxs[j];
                    err=cudaMemcpyAsync(b.drec+b.rec_at[(size_t)i],records[i],entries[i]->total_bytes,
                                        cudaMemcpyHostToDevice,L.stream);
                }
            }
        } else if(lane_rec_pinned[l]) {
            for(size_t j=0;j<idxs.size() && err==cudaSuccess;j++) {
                const int i=idxs[j];
                err=cudaMemcpyAsync(b.drec+b.rec_at[(size_t)i],records[i],entries[i]->total_bytes,
                                    cudaMemcpyHostToDevice,L.stream);
            }
        } else {
            err=cudaMemcpyAsync(b.drec+lane_rec_off[l],b.hrec+lane_rec_off[l],lane_rec_bytes[l],
                                cudaMemcpyHostToDevice,L.stream);
        }
        if(err==cudaSuccess) lane_active[l]=true;
        if(err==cudaSuccess && L.err_dirty) {
            err=cudaMemsetAsync(L.derr,0,4u*L.derr_cap,L.stream);
            if(err==cudaSuccess) L.err_dirty=false;
        }
        const size_t nvalid=L.drecs.size();
        if(err==cudaSuccess && uniform_G) {
            const uint32_t W=wnr4_cuda_choose_warps((size_t)ntiles_rec*nvalid);
            Wnr4CudaBatchGeo bg={};
            bg.kind=hmodel->kind; bg.G=batch_G; bg.nrecs=(uint32_t)nvalid;
            for(uint32_t k=0;k<3u;k++) { bg.cells[k]=batch_geo.cells[k]; bg.scols[k]=batch_geo.scols[k]; }
            for(uint32_t k=0;k<4u;k++) bg.tile_base[k]=tile_base[k];
            uint32_t blk=0u;
            for(uint32_t k=0;k<3u;k++) {
                bg.mat_blocks[k]=blk;
                const uint32_t mt=(bg.tile_base[k+1u]-bg.tile_base[k])*(uint32_t)nvalid;
                blk+=(mt+W-1u)/W;
            }
            bg.mat_blocks[3]=blk;
            if(nvalid<=WNR4_CUDA_INLINE_RECS) {
                Wnr4InlineRecs irecs={};
                std::memcpy(irecs.r,L.drecs.data(),sizeof(Wnr4CudaDirectRec)*nvalid);
                err=wex_cuda_launch_recs_graph(L,*tables,bg,&irecs,nullptr,W);
            } else {
                const size_t igrow=nvalid<64u ? 64u : nvalid;
                if(!b.grow_dev(L.ddir,L.ddir_cap,nvalid,igrow) || !b.grow_host(L.hdir,L.hdir_cap,nvalid,igrow))
                    err=cudaErrorMemoryAllocation;
                else {
                    std::memcpy(L.hdir,L.drecs.data(),sizeof(Wnr4CudaDirectRec)*nvalid);
                    err=cudaMemcpyAsync(L.ddir,L.hdir,sizeof(Wnr4CudaDirectRec)*nvalid,cudaMemcpyHostToDevice,L.stream);
                    if(err==cudaSuccess) err=wex_cuda_launch_recs_graph(L,*tables,bg,nullptr,L.ddir,W);
                }
            }
        } else if(err==cudaSuccess) {
            /* Mixed-G or mixed-geometry fallback: per-tile job-list API. */
            for(int k=0;k<3;k++) {
                L.by_m[k].clear();
                if(L.by_m[k].capacity()<idxs.size()*512u) L.by_m[k].reserve(idxs.size()*512u);
            }
            if(!b.grow_dev(L.dinfo,L.dinfo_cap,idxs.size(),idxs.size()<8u?8u:idxs.size()) ||
               !b.grow_host(L.hinfo,L.hinfo_cap,idxs.size(),idxs.size()<8u?8u:idxs.size())) {
                err=cudaErrorMemoryAllocation;
            } else {
                std::memset(L.hinfo,0,sizeof(Wnr4CudaRec)*idxs.size());
                for(size_t j=0;j<idxs.size();j++) {
                    const int i=idxs[j];
                    const WexEntry *e=entries[i];
                    unsigned char *ds[3],*dw[3];
                    for(int m=0;m<3;m++) {
                        ds[m]=dst_host ? b.draw+b.raw_at[(size_t)i]+e->scale_offsets[m] : dst_scale[3*i+m];
                        dw[m]=dst_host ? b.draw+b.raw_at[(size_t)i]+e->weight_offsets[m] : dst_weight[3*i+m];
                    }
                    if(wnr4_cuda_plan(&b.geos[(size_t)i],hmodel,records[i],e->total_bytes,b.parsed[(size_t)i].owner,
                                      b.drec+b.rec_at[(size_t)i],(uint32_t)j,ds,dw,&L.hinfo[j],L.by_m)) {
                        status[i]=-1;
                    }
                }
                const size_t njobs_cap=wnr4_cuda_jobs_cap(L.by_m,nullptr);
                if(!b.ensure_jobs(l,idxs.size(),njobs_cap+1u,n>1)) {
                    err=cudaErrorMemoryAllocation;
                } else {
                    size_t njobs=0;
                    const uint32_t W=wnr4_cuda_jobs_into(L.by_m,L.hjob,&njobs);
                    err=cudaMemcpyAsync(L.dinfo,L.hinfo,sizeof(Wnr4CudaRec)*idxs.size(),cudaMemcpyHostToDevice,L.stream);
                    if(err==cudaSuccess && njobs) err=cudaMemcpyAsync(L.djob,L.hjob,sizeof(Wnr4CudaJob)*njobs,cudaMemcpyHostToDevice,L.stream);
                    if(err==cudaSuccess && njobs) err=wnr4_cuda_launch_w(*tables,L.djob,(uint32_t)njobs,L.dinfo,L.derr,W,L.stream);
                }
            }
        }
        /* Flush lane 0's H2D+kernel command batch immediately while CPU prepares lane 1. */
        if(l==0 && nlanes==2 && err==cudaSuccess) (void)cudaStreamQuery(L.stream);
        lane_err[l]=err;
    }
    /* Phase 2: enqueue D2H(herr) (+ D2H of decoded slabs when scratch_dst or staging into private b.hraw). */
    for(int l=0;l<nlanes;l++) {
        if(!lane_active[l] || lane_err[l]!=cudaSuccess) continue;
        WexCudaWnr4Lane &L=b.lanes[l];
        const std::vector<int> &idxs=b.lane_recs[l];
        cudaError_t err=cudaMemcpyAsync(L.herr,L.derr,4u*idxs.size(),cudaMemcpyDeviceToHost,L.stream);
        if(dst_host && err==cudaSuccess) {
            if(!lane_dst_pinned[l]) {
                /* Pageable caller dst_host: single coalesced D2H into private pinned b.hraw.
                 * Works for BOTH scratch and strict modes in one sync (strict copies to dst_host[i]
                 * only if herr[j] == 0, leaving failed caller buffers untouched). */
                err=cudaMemcpyAsync(b.hraw+lane_raw_off[l],b.draw+lane_raw_off[l],lane_raw_bytes[l],
                                    cudaMemcpyDeviceToHost,L.stream);
            } else if(scratch_dst) {
                for(size_t j=0;j<idxs.size() && err==cudaSuccess;j++) {
                    const int i=idxs[j];
                    if(status[i]!=2) continue;
                    err=cudaMemcpyAsync(dst_host[i],b.draw+b.raw_at[(size_t)i],(size_t)b.raws[(size_t)i],
                                        cudaMemcpyDeviceToHost,L.stream);
                }
            }
        }
        lane_err[l]=err;
    }
    /* Phase 3: sync each lane, report statuses, copy out pageable hraw (or strict pinned D2H). */
    bool d2h_queued[2]={false,false};
    for(int l=0;l<nlanes;l++) {
        WexCudaWnr4Lane &L=b.lanes[l];
        const std::vector<int> &idxs=b.lane_recs[l];
        if(lane_active[l]) {
            cudaError_t se=cudaStreamSynchronize(L.stream);
            if(lane_err[l]==cudaSuccess) lane_err[l]=se;
        }
        if(lane_err[l]!=cudaSuccess) {
            (void)cudaGetLastError();
            L.err_dirty=true;
            for(int i : idxs) if(status[i]==2) status[i]=1;
            continue;
        }
        for(size_t j=0;j<idxs.size();j++) {
            const int i=idxs[j];
            if(status[i]!=2) continue;
            if(L.herr[j]) { L.err_dirty=true; status[i]=-1; continue; }
            if(!dst_host) {
                status[i]=0;
            } else if(!lane_dst_pinned[l]) {
                std::memcpy(dst_host[i],b.hraw+b.raw_at[(size_t)i],(size_t)b.raws[(size_t)i]);
                status[i]=0;
            } else if(scratch_dst) {
                status[i]=0;
            } else {
                /* Strict non-scratch pinned dst_host: D2H only after herr[j] == 0 so failed records leave dst untouched. */
                if(cudaMemcpyAsync(dst_host[i],b.draw+b.raw_at[(size_t)i],(size_t)b.raws[(size_t)i],
                                   cudaMemcpyDeviceToHost,L.stream)!=cudaSuccess) {
                    (void)cudaGetLastError(); status[i]=1; continue;
                }
                status[i]=-2;
                d2h_queued[l]=true;
            }
        }
    }
    for(int l=0;l<nlanes;l++) {
        if(!d2h_queued[l]) continue;
        bool copied=cudaStreamSynchronize(b.lanes[l].stream)==cudaSuccess;
        if(!copied) (void)cudaGetLastError();
        for(int i : b.lane_recs[l]) if(status[i]==-2) status[i]=copied ? 0 : 1;
    }
    return failures();
}

/* ---- WNR4-I4 (codec 8, kind 3 = int4-g64) model registry and decode ------ */
struct WexCudaWnr4I4Model {
    Wnr4I4Model host;
    std::atomic<unsigned char *> dev[16];
    WexCudaWnr4I4Model() : host{} { for(int i=0;i<16;i++) dev[i].store(nullptr,std::memory_order_relaxed); }
};
static std::mutex wex_cuda_wnr4_i4_mutex;
static WexCudaWnr4I4Model *wex_cuda_wnr4_i4_models[WEX_CUDA_NR2_MAX_MODELS];
static std::atomic<int> wex_cuda_wnr4_i4_count{0};

WEX_CUDA_EXPORT int wex_cuda_register_wnr4_i4_model(const unsigned char *blob,size_t bytes) {
    Wnr4I4Model probe;
    if(!blob || wnr4_i4_model_open(blob,bytes,&probe)) return -1;
    std::lock_guard<std::mutex> lock(wex_cuda_wnr4_i4_mutex);
    int cnt=wex_cuda_wnr4_i4_count.load(std::memory_order_relaxed);
    for(int i=0;i<cnt;i++)
        if(wex_cuda_wnr4_i4_models[i]->host.id==probe.id) { wnr4_i4_model_free(&probe); return 0; }
    if(cnt>=WEX_CUDA_NR2_MAX_MODELS) { wnr4_i4_model_free(&probe); return 1; }
    WexCudaWnr4I4Model *m=new(std::nothrow) WexCudaWnr4I4Model();
    if(!m) { wnr4_i4_model_free(&probe); return 1; }
    m->host=probe;
    wex_cuda_wnr4_i4_models[cnt]=m;
    wex_cuda_wnr4_i4_count.store(cnt+1,std::memory_order_release);
    return 0;
}

static int wex_cuda_wnr4_i4_tables(uint32_t id,int device,const Wnr4I4Model **host_out,const unsigned char **tab_out) {
    if(device<0 || device>=16) return 1;
    int cnt=wex_cuda_wnr4_i4_count.load(std::memory_order_acquire);
    WexCudaWnr4I4Model *m=nullptr;
    for(int i=0;i<cnt;i++)
        if(wex_cuda_wnr4_i4_models[i]->host.id==id) { m=wex_cuda_wnr4_i4_models[i]; break; }
    if(!m) return 1;
    unsigned char *dp=m->dev[device].load(std::memory_order_acquire);
    if(dp) { *host_out=&m->host; *tab_out=dp; return 0; }
    std::lock_guard<std::mutex> lock(wex_cuda_wnr4_i4_mutex);
    dp=m->dev[device].load(std::memory_order_relaxed);
    if(!dp) {
        std::vector<unsigned char> img(wnr4_i4_cuda_table_bytes());
        wnr4_i4_cuda_table_image(&m->host,img.data());
        if(cudaSetDevice(device)!=cudaSuccess || cudaMalloc(&dp,img.size())!=cudaSuccess ||
           cudaMemcpy(dp,img.data(),img.size(),cudaMemcpyHostToDevice)!=cudaSuccess) {
            (void)cudaGetLastError();
            if(dp) cudaFree(dp);
            return 1;
        }
        m->dev[device].store(dp,std::memory_order_release);
    }
    *host_out=&m->host;
    *tab_out=dp;
    return 0;
}

struct WexCudaWnr4I4Lane {
    Wnr4I4CudaRec *direc=nullptr,*hirec=nullptr; size_t direc_cap=0,hirec_cap=0;
    Wnr4I4CudaJob *djob=nullptr,*hjob=nullptr; size_t djob_cap=0,hjob_cap=0;
    uint32_t *derr=nullptr,*herr=nullptr; size_t derr_cap=0,herr_cap=0;
    bool err_dirty=true;
    cudaStream_t stream=nullptr;
    std::vector<Wnr4I4CudaRec> irecs;
    std::vector<Wnr4I4CudaJob> by_m[3],jobs;
    void clear() {
        if(stream) cudaStreamSynchronize(stream);
        if(direc) cudaFree(direc); if(hirec) cudaFreeHost(hirec);
        if(djob) cudaFree(djob); if(hjob) cudaFreeHost(hjob);
        if(derr) cudaFree(derr); if(herr) cudaFreeHost(herr);
        if(stream) cudaStreamDestroy(stream);
        direc=hirec=nullptr; djob=hjob=nullptr; derr=herr=nullptr; stream=nullptr;
        direc_cap=hirec_cap=djob_cap=hjob_cap=derr_cap=herr_cap=0;
        err_dirty=true;
    }
};

struct WexCudaWnr4I4Buf {
    unsigned char *hrec=nullptr,*drec=nullptr,*draw=nullptr,*hraw=nullptr;
    size_t hrec_cap=0,drec_cap=0,draw_cap=0,hraw_cap=0;
    WexCudaWnr4I4Lane lanes[2];
    int dev_id=-1;
    std::vector<size_t> rec_at,raw_at;
    std::vector<Wnr4I4Record> parsed;
    std::vector<int> parsed_ok;
    std::vector<int> lane_recs[2];
    int device() const { return dev_id; }
    ~WexCudaWnr4I4Buf() { clear(); }
    void clear() {
        lanes[0].clear(); lanes[1].clear();
        if(hrec) cudaFreeHost(hrec); if(drec) cudaFree(drec);
        if(draw) cudaFree(draw); if(hraw) cudaFreeHost(hraw);
        hrec=drec=draw=hraw=nullptr;
        hrec_cap=drec_cap=draw_cap=hraw_cap=0;
        dev_id=-1;
    }
    template<typename T> static bool grow_dev(T *&p,size_t &cap,size_t n,size_t grow_to=0) {
        if(n<=cap) return true;
        size_t alloc_n=grow_to>n ? grow_to : n;
        if(p) cudaFree(p); p=nullptr; cap=0;
        if(cudaMalloc((void**)&p,alloc_n*sizeof(T))!=cudaSuccess) {
            (void)cudaGetLastError();
            if(alloc_n==n || cudaMalloc((void**)&p,n*sizeof(T))!=cudaSuccess) { (void)cudaGetLastError(); return false; }
            alloc_n=n;
        }
        cap=alloc_n; return true;
    }
    template<typename T> static bool grow_host(T *&p,size_t &cap,size_t n,size_t grow_to=0) {
        if(n<=cap) return true;
        size_t alloc_n=grow_to>n ? grow_to : n;
        if(p) cudaFreeHost(p); p=nullptr; cap=0;
        if(cudaMallocHost((void**)&p,alloc_n*sizeof(T))!=cudaSuccess) {
            (void)cudaGetLastError();
            if(alloc_n==n || cudaMallocHost((void**)&p,n*sizeof(T))!=cudaSuccess) { (void)cudaGetLastError(); return false; }
            alloc_n=n;
        }
        cap=alloc_n; return true;
    }
    bool ensure(int dev,size_t rec_bytes,size_t raw_bytes,size_t nrecs,int nlanes,const size_t lane_n[2],bool need_raw=true) {
        if(dev_id>=0 && dev_id!=dev) { int keep=-1; cudaGetDevice(&keep); cudaSetDevice(dev_id); clear(); if(keep>=0) cudaSetDevice(keep); }
        dev_id=dev;
        for(int l=0;l<nlanes;l++) {
            if(!lanes[l].stream && cudaStreamCreateWithFlags(&lanes[l].stream,cudaStreamNonBlocking)!=cudaSuccess) {
                (void)cudaGetLastError(); lanes[l].stream=nullptr; return false;
            }
        }
        /* Pre-size batched workspace to 16 records so climbing waves (2 -> 4 -> 8 -> 16)
         * do not trigger repeated cudaFree implicit syncs. */
        const size_t rec_grow=(nrecs>1 && nrecs<16) ? (rec_bytes/nrecs+4096u)*16u : rec_bytes;
        const size_t raw_grow=(need_raw && nrecs>1 && nrecs<16) ? (raw_bytes/nrecs+4096u)*16u : raw_bytes;
        if(!grow_host(hrec,hrec_cap,rec_bytes,rec_grow) || !grow_dev(drec,drec_cap,rec_bytes,rec_grow) ||
           (need_raw && (!grow_dev(draw,draw_cap,raw_bytes,raw_grow) || !grow_host(hraw,hraw_cap,raw_bytes,raw_grow))))
            return false;
        for(int l=0;l<nlanes;l++) {
            size_t ln=lane_n[l] ? lane_n[l] : 1u;
            size_t ln_grow=(nrecs>1 && ln<16u) ? 16u : ln;
            WexCudaWnr4I4Lane &L=lanes[l];
            if(ln>L.derr_cap) L.err_dirty=true;
            if(!grow_dev(L.derr,L.derr_cap,ln,ln_grow) || !grow_host(L.herr,L.herr_cap,ln,ln_grow))
                return false;
        }
        return true;
    }
};
static WexCudaPool<WexCudaWnr4I4Buf> &wex_cuda_wnr4_i4_pool() { static auto *pool=new WexCudaPool<WexCudaWnr4I4Buf>(); return *pool; }

static int wex_cuda_decode_wnr4_i4_batch_impl(
    int n,uint32_t nmat,const uint32_t *rows,const uint32_t *cols,uint32_t pairs,
    const unsigned char *const *records,const size_t *totals,const uint32_t *owners,
    int device,unsigned char *const *dst,int *status,bool to_device) {
    if(n<=0) return 0;
    if(!status) return n;
    Wnr4I4Geo g;
    if(!rows || !cols || !records || !totals || !owners || !dst || wnr4_i4_geo(&g,nmat,rows,cols,pairs)) {
        for(int i=0;i<n;i++) status[i]=-1;
        return n;
    }
    /* Negative device requests pure CPU fallback without touching CUDA/WDDM (e.g. inside cc_wait_host). */
    if(device<0) { for(int i=0;i<n;i++) status[i]=1; return n; }
    if(cudaSetDevice(device)!=cudaSuccess) { (void)cudaGetLastError(); for(int i=0;i<n;i++) status[i]=1; return n; }
    WexCudaLease<WexCudaWnr4I4Buf> lease(wex_cuda_wnr4_i4_pool());
    if(!lease.w) { for(int i=0;i<n;i++) status[i]=1; return n; }
    WexCudaWnr4I4Buf &b=*lease.w;
    auto failures=[&] { int bad=0; for(int i=0;i<n;i++) bad+=status[i]!=0; return bad; };

    const size_t raw_stride=((size_t)g.raw+255u)&~(size_t)255u;
    uint32_t model_id=0;
    int valid_count=0;
    b.rec_at.assign((size_t)n,0);
    b.raw_at.assign((size_t)n,0);
    b.parsed.resize((size_t)n);
    b.parsed_ok.assign((size_t)n,0);

    for(int i=0;i<n;i++) {
        status[i]=-1;
        Wnr4I4Record r;
        if(!records[i] || !dst[i] || totals[i]<WNR4_HEADER_BYTES ||
           wnr4_i4_parse(records[i],totals[i],&g,&r) || r.owner!=owners[i] || r.G>WNR4_I4_CUDA_MAX_G) continue;
        if(model_id && r.model_id!=model_id) { status[i]=1; continue; }
        model_id=r.model_id;
        b.parsed[(size_t)i]=r;
        b.parsed_ok[(size_t)i]=1;
        status[i]=2;
        valid_count++;
    }
    if(!model_id || !valid_count) return failures();
    const Wnr4I4Model *hmodel=nullptr; const unsigned char *dtab=nullptr;
    if(wex_cuda_wnr4_i4_tables(model_id,device,&hmodel,&dtab)) {
        for(int i=0;i<n;i++) if(status[i]==2) status[i]=1;
        return failures();
    }
    /* 2-stream overlap when >= 4 valid records (warm-start / prefill waves), matching WNR4-MX. */
    const int nlanes=valid_count>=4 ? 2 : 1;
    const int half=nlanes==2 ? valid_count/2 : valid_count;
    b.lane_recs[0].clear(); b.lane_recs[1].clear();
    for(int i=0,seen=0;i<n;i++) {
        if(!b.parsed_ok[(size_t)i]) continue;
        b.lane_recs[seen<half ? 0 : 1].push_back(i);
        seen++;
    }
    size_t rec_bytes=0,raw_bytes=0;
    size_t lane_rec_off[2]={0,0},lane_rec_bytes[2]={0,0};
    size_t lane_raw_off[2]={0,0},lane_raw_bytes[2]={0,0};
    const size_t lane_n[2]={b.lane_recs[0].size(),b.lane_recs[1].size()};
    for(int l=0;l<nlanes;l++) {
        lane_rec_off[l]=rec_bytes;
        lane_raw_off[l]=raw_bytes;
        for(int i : b.lane_recs[l]) {
            b.rec_at[(size_t)i]=rec_bytes; rec_bytes+=(totals[i]+255u)&~(size_t)255u;
            b.raw_at[(size_t)i]=raw_bytes; raw_bytes+=raw_stride;
        }
        lane_rec_bytes[l]=rec_bytes-lane_rec_off[l];
        lane_raw_bytes[l]=raw_bytes-lane_raw_off[l];
    }
    if(!b.ensure(device,rec_bytes?rec_bytes:256u,raw_bytes?raw_bytes:256u,(size_t)valid_count,nlanes,lane_n,!to_device)) {
        for(int i=0;i<n;i++) if(status[i]==2) status[i]=1;
        return failures();
    }

    cudaError_t lane_err[2]={cudaSuccess,cudaSuccess};
    bool lane_active[2]={false,false};
    /* Phase 1: pack + enqueue H2D + kernel for each lane before any D2H so lane 1's H2D
     * overlaps lane 0's kernel and never head-of-line blocks behind lane 0's D2H. */
    for(int l=0;l<nlanes;l++) {
        WexCudaWnr4I4Lane &L=b.lanes[l];
        const std::vector<int> &idxs=b.lane_recs[l];
        if(idxs.empty()) continue;
        L.irecs.clear();
        L.irecs.reserve(idxs.size());
        uint32_t batch_G=0,ntiles_rec=0,tile_base[4]={};
        bool uniform_G=true;
        for(size_t j=0;j<idxs.size();j++) {
            const int i=idxs[j];
            const Wnr4I4Record &r=b.parsed[(size_t)i];
            std::memcpy(b.hrec+b.rec_at[(size_t)i],records[i],totals[i]);
            if(L.irecs.empty()) {
                batch_G=r.G; ntiles_rec=r.ntiles;
                for(uint32_t k=0;k<4u;k++) tile_base[k]=r.tile_base[k];
            } else if(r.G!=batch_G) uniform_G=false;
            Wnr4I4CudaRec rec={};
            rec.rec=b.drec+b.rec_at[(size_t)i];
            rec.dst=to_device ? dst[i] : (b.draw+b.raw_at[(size_t)i]);
            rec.owner=r.owner;
            rec.rec_idx=(uint32_t)j;
            rec.bases_at=(uint32_t)(r.bases-records[i]);
            rec.data_at=(uint32_t)(r.data-records[i]);
            rec.payload=r.payload;
            for(uint32_t k=0;k<3u;k++) rec.anchor[k]=(uint16_t)r.anchor[k];
            L.irecs.push_back(rec);
        }
        const size_t nvalid=L.irecs.size();
        cudaError_t err=cudaMemcpyAsync(b.drec+lane_rec_off[l],b.hrec+lane_rec_off[l],lane_rec_bytes[l],
                                        cudaMemcpyHostToDevice,L.stream);
        if(err==cudaSuccess) lane_active[l]=true;
        if(err==cudaSuccess && L.err_dirty) {
            err=cudaMemsetAsync(L.derr,0,4u*L.derr_cap,L.stream);
            if(err==cudaSuccess) L.err_dirty=false;
        }
        if(err==cudaSuccess && uniform_G) {
            const uint32_t W=wnr4_i4_cuda_choose_warps((size_t)ntiles_rec*nvalid);
            Wnr4I4CudaBatchGeo bg={};
            bg.nmat=g.nmat; bg.G=batch_G; bg.pairs=g.pairs; bg.nrecs=(uint32_t)nvalid;
            for(uint32_t k=0;k<3u;k++) {
                bg.cells[k]=g.cells[k]; bg.gc[k]=g.gc[k]; bg.nbc[k]=g.nbc[k];
                bg.bbase[k]=g.bbase[k]; bg.coff[k]=g.coff[k]; bg.soff[k]=g.soff[k];
            }
            for(uint32_t k=0;k<4u;k++) bg.tile_base[k]=tile_base[k];
            uint32_t blk=0u;
            for(uint32_t k=0;k<3u;k++) {
                bg.mat_blocks[k]=blk;
                if(k<g.nmat) {
                    const uint32_t mt=(bg.tile_base[k+1u]-bg.tile_base[k])*(uint32_t)nvalid;
                    blk+=(mt+W-1u)/W;
                }
            }
            bg.mat_blocks[3]=blk;
            if(nvalid<=WNR4_I4_CUDA_INLINE_RECS) {
                Wnr4I4InlineRecs irecs={};
                std::memcpy(irecs.r,L.irecs.data(),sizeof(Wnr4I4CudaRec)*nvalid);
                err=wnr4_i4_cuda_launch_recs(dtab,hmodel->id,bg,irecs,W,L.derr,L.stream);
            } else {
                const size_t igrow=nvalid<16u ? 16u : nvalid;
                if(!b.grow_dev(L.direc,L.direc_cap,nvalid,igrow) || !b.grow_host(L.hirec,L.hirec_cap,nvalid,igrow))
                    err=cudaErrorMemoryAllocation;
                else {
                    std::memcpy(L.hirec,L.irecs.data(),sizeof(Wnr4I4CudaRec)*nvalid);
                    err=cudaMemcpyAsync(L.direc,L.hirec,sizeof(Wnr4I4CudaRec)*nvalid,cudaMemcpyHostToDevice,L.stream);
                    if(err==cudaSuccess) err=wnr4_i4_cuda_launch_recs_ptr(dtab,hmodel->id,bg,L.direc,W,L.derr,L.stream);
                }
            }
        } else if(err==cudaSuccess) {
            for(int k=0;k<3;k++) L.by_m[k].clear();
            L.jobs.clear();
            for(size_t j=0;j<idxs.size();j++) {
                const int i=idxs[j];
                if(wnr4_i4_cuda_plan(&g,hmodel,records[i],totals[i],owners[i],b.drec+b.rec_at[(size_t)i],(uint32_t)j,
                                     to_device ? dst[i] : (b.draw+b.raw_at[(size_t)i]),L.by_m)) status[i]=-1;
            }
            const uint32_t W=wnr4_i4_cuda_jobs(L.by_m,L.jobs);
            if(!L.jobs.empty()) {
                const size_t jneed=L.jobs.size()+1u;
                const size_t jgrow=L.djob_cap ? (jneed>L.djob_cap*2u ? jneed : L.djob_cap*2u) : (jneed<4096u ? 4096u : jneed);
                if(!b.grow_dev(L.djob,L.djob_cap,jneed,jgrow) || !b.grow_host(L.hjob,L.hjob_cap,jneed,jgrow))
                    err=cudaErrorMemoryAllocation;
                else {
                    std::memcpy(L.hjob,L.jobs.data(),sizeof(Wnr4I4CudaJob)*L.jobs.size());
                    err=cudaMemcpyAsync(L.djob,L.hjob,sizeof(Wnr4I4CudaJob)*L.jobs.size(),cudaMemcpyHostToDevice,L.stream);
                    if(err==cudaSuccess) err=wnr4_i4_cuda_launch(dtab,hmodel->id,L.djob,(uint32_t)L.jobs.size(),W,L.derr,L.stream);
                }
            }
        }
        if(l==0 && nlanes==2 && err==cudaSuccess) (void)cudaStreamQuery(L.stream);
        lane_err[l]=err;
    }
    /* Phase 2: enqueue D2H(herr) (+ D2H(hraw) only when decoding to host). */
    for(int l=0;l<nlanes;l++) {
        if(!lane_active[l] || lane_err[l]!=cudaSuccess) continue;
        WexCudaWnr4I4Lane &L=b.lanes[l];
        const size_t ln=b.lane_recs[l].size();
        cudaError_t err=cudaMemcpyAsync(L.herr,L.derr,4u*ln,cudaMemcpyDeviceToHost,L.stream);
        if(!to_device && err==cudaSuccess)
            err=cudaMemcpyAsync(b.hraw+lane_raw_off[l],b.draw+lane_raw_off[l],lane_raw_bytes[l],
                                cudaMemcpyDeviceToHost,L.stream);
        lane_err[l]=err;
    }
    /* Phase 3: sync each lane and copy out its decoded records (host mode only). */
    for(int l=0;l<nlanes;l++) {
        WexCudaWnr4I4Lane &L=b.lanes[l];
        const std::vector<int> &idxs=b.lane_recs[l];
        if(lane_active[l]) {
            cudaError_t se=cudaStreamSynchronize(L.stream);
            if(lane_err[l]==cudaSuccess) lane_err[l]=se;
        }
        if(lane_err[l]!=cudaSuccess) {
            (void)cudaGetLastError();
            L.err_dirty=true;
            for(int i : idxs) if(status[i]==2) status[i]=1;
            continue;
        }
        for(size_t j=0;j<idxs.size();j++) {
            const int i=idxs[j];
            if(status[i]!=2) continue;
            if(L.herr[j]) { L.err_dirty=true; status[i]=-1; continue; }
            if(!to_device) std::memcpy(dst[i],b.hraw+b.raw_at[(size_t)i],(size_t)g.raw);
            status[i]=0;
        }
    }
    return failures();
}

WEX_CUDA_EXPORT int wex_cuda_decode_wnr4_i4_batch_to_host(
    int n,uint32_t nmat,const uint32_t *rows,const uint32_t *cols,uint32_t pairs,
    const unsigned char *const *records,const size_t *totals,const uint32_t *owners,
    int device,unsigned char *const *dst,int *status) {
    return wex_cuda_decode_wnr4_i4_batch_impl(n,nmat,rows,cols,pairs,records,totals,owners,device,dst,status,false);
}

WEX_CUDA_EXPORT int wex_cuda_decode_wnr4_i4_batch_to_device(
    int n,uint32_t nmat,const uint32_t *rows,const uint32_t *cols,uint32_t pairs,
    const unsigned char *const *records,const size_t *totals,const uint32_t *owners,
    int device,unsigned char *const *dst_dev,int *status) {
    return wex_cuda_decode_wnr4_i4_batch_impl(n,nmat,rows,cols,pairs,records,totals,owners,device,dst_dev,status,true);
}

/* ---- WNR4-GG (codec 8, kind 2 = GGUF Q2_0/IQ4_NL) model registry & decode - */
struct WexCudaWnr4GgModel {
    Wnr4GgModel host;
    std::atomic<unsigned char *> dev[16];
    WexCudaWnr4GgModel() : host{} { for(int i=0;i<16;i++) dev[i].store(nullptr,std::memory_order_relaxed); }
};
static std::mutex wex_cuda_wnr4_gg_mutex;
static WexCudaWnr4GgModel *wex_cuda_wnr4_gg_models[WEX_CUDA_NR2_MAX_MODELS];
static std::atomic<int> wex_cuda_wnr4_gg_count{0};

WEX_CUDA_EXPORT int wex_cuda_register_wnr4_gg_model(const unsigned char *blob,size_t bytes) {
    Wnr4GgModel probe;
    if(!blob || wnr4_gg_model_open(blob,bytes,&probe)) return -1;
    std::lock_guard<std::mutex> lock(wex_cuda_wnr4_gg_mutex);
    int cnt=wex_cuda_wnr4_gg_count.load(std::memory_order_relaxed);
    for(int i=0;i<cnt;i++)
        if(wex_cuda_wnr4_gg_models[i]->host.id==probe.id) { wnr4_gg_model_free(&probe); return 0; }
    if(cnt>=WEX_CUDA_NR2_MAX_MODELS) { wnr4_gg_model_free(&probe); return 1; }
    WexCudaWnr4GgModel *m=new(std::nothrow) WexCudaWnr4GgModel();
    if(!m) { wnr4_gg_model_free(&probe); return 1; }
    m->host=probe;
    wex_cuda_wnr4_gg_models[cnt]=m;
    wex_cuda_wnr4_gg_count.store(cnt+1,std::memory_order_release);
    return 0;
}

static int wex_cuda_wnr4_gg_tables(uint32_t id,int device,const Wnr4GgModel **host_out,const unsigned char **tab_out) {
    if(device<0 || device>=16) return 1;
    int cnt=wex_cuda_wnr4_gg_count.load(std::memory_order_acquire);
    WexCudaWnr4GgModel *m=nullptr;
    for(int i=0;i<cnt;i++)
        if(wex_cuda_wnr4_gg_models[i]->host.id==id) { m=wex_cuda_wnr4_gg_models[i]; break; }
    if(!m) return 1;
    unsigned char *dp=m->dev[device].load(std::memory_order_acquire);
    if(dp) { *host_out=&m->host; *tab_out=dp; return 0; }
    std::lock_guard<std::mutex> lock(wex_cuda_wnr4_gg_mutex);
    dp=m->dev[device].load(std::memory_order_relaxed);
    if(!dp) {
        std::vector<unsigned char> img(wnr4_gg_cuda_table_bytes());
        wnr4_gg_cuda_table_image(&m->host,img.data());
        if(cudaSetDevice(device)!=cudaSuccess || cudaMalloc(&dp,img.size())!=cudaSuccess ||
           cudaMemcpy(dp,img.data(),img.size(),cudaMemcpyHostToDevice)!=cudaSuccess) {
            (void)cudaGetLastError();
            if(dp) cudaFree(dp);
            return 1;
        }
        m->dev[device].store(dp,std::memory_order_release);
    }
    *host_out=&m->host;
    *tab_out=dp;
    return 0;
}

struct WexCudaWnr4GgBuf {
    unsigned char *hrec=nullptr,*drec=nullptr,*draw=nullptr,*hraw=nullptr;
    size_t hrec_cap=0,drec_cap=0,draw_cap=0,hraw_cap=0;
    Wnr4GgCudaJob *djob=nullptr,*hjob=nullptr; size_t djob_cap=0,hjob_cap=0;
    Wnr4GgCudaCopy *dcp=nullptr,*hcp=nullptr; size_t dcp_cap=0,hcp_cap=0;
    uint32_t *derr=nullptr,*herr=nullptr; size_t derr_cap=0,herr_cap=0;
    cudaStream_t stream=nullptr;
    int dev_id=-1;
    std::vector<Wnr4GgCudaJob> by_sub[2],jobs;
    std::vector<Wnr4GgCudaCopy> copies;
    int device() const { return dev_id; }
    ~WexCudaWnr4GgBuf() { clear(); }
    void clear() {
        if(stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); }
        if(hrec) cudaFreeHost(hrec); if(drec) cudaFree(drec);
        if(draw) cudaFree(draw); if(hraw) cudaFreeHost(hraw);
        if(djob) cudaFree(djob); if(hjob) cudaFreeHost(hjob);
        if(dcp) cudaFree(dcp); if(hcp) cudaFreeHost(hcp);
        if(derr) cudaFree(derr); if(herr) cudaFreeHost(herr);
        hrec=drec=draw=hraw=nullptr; djob=hjob=nullptr; dcp=hcp=nullptr; derr=herr=nullptr; stream=nullptr;
        hrec_cap=drec_cap=draw_cap=hraw_cap=djob_cap=hjob_cap=dcp_cap=hcp_cap=derr_cap=herr_cap=0;
        dev_id=-1;
    }
};
static WexCudaPool<WexCudaWnr4GgBuf> &wex_cuda_wnr4_gg_pool() { static auto *pool=new WexCudaPool<WexCudaWnr4GgBuf>(); return *pool; }

WEX_CUDA_EXPORT int wex_cuda_decode_wnr4_gg_batch_to_host(
    int n,uint32_t nseg,const uint32_t *types,const uint32_t *seg_bytes,
    const unsigned char *const *records,const size_t *totals,const uint32_t *owners,
    int device,unsigned char *const *dst,int *status) {
    if(n<=0) return 0;
    if(!status) return n;
    Wnr4GgGeo g;
    if(!types || !seg_bytes || !records || !totals || !owners || !dst || wnr4_gg_geo(&g,nseg,types,seg_bytes)) {
        for(int i=0;i<n;i++) status[i]=-1;
        return n;
    }
    if(device<0 || cudaSetDevice(device)!=cudaSuccess) {
        if(device>=0) (void)cudaGetLastError();
        for(int i=0;i<n;i++) status[i]=1;
        return n;
    }
    WexCudaLease<WexCudaWnr4GgBuf> lease(wex_cuda_wnr4_gg_pool());
    if(!lease.w) { for(int i=0;i<n;i++) status[i]=1; return n; }
    WexCudaWnr4GgBuf &b=*lease.w;
    auto failures=[&] { int bad=0; for(int i=0;i<n;i++) bad+=status[i]!=0; return bad; };
    const size_t raw_stride=((size_t)g.raw+255u)&~(size_t)255u;
    std::vector<size_t> rec_at((size_t)n,0), raw_at((size_t)n,0);
    std::vector<int> valid_idx;
    uint32_t model_id=0;
    size_t rec_bytes=0, raw_bytes=0;
    for(int i=0;i<n;i++) {
        status[i]=-1;
        Wnr4GgRecord r;
        if(!records[i] || !dst[i] || totals[i]<WNR4_HEADER_BYTES || wnr4_gg_parse(records[i],totals[i],&g,&r) || r.owner!=owners[i]) continue;
        if(model_id && r.model_id!=model_id) { status[i]=1; continue; }
        model_id=r.model_id;
        rec_at[(size_t)i]=rec_bytes; rec_bytes+=(totals[i]+255u)&~(size_t)255u;
        raw_at[(size_t)i]=raw_bytes; raw_bytes+=raw_stride;
        status[i]=2;
        valid_idx.push_back(i);
    }
    if(!model_id || valid_idx.empty()) return failures();
    const Wnr4GgModel *hmodel=nullptr; const unsigned char *dtab=nullptr;
    if(wex_cuda_wnr4_gg_tables(model_id,device,&hmodel,&dtab)) {
        for(int i : valid_idx) status[i]=1;
        return failures();
    }
    if(b.dev_id>=0 && b.dev_id!=device) { int keep=-1; cudaGetDevice(&keep); cudaSetDevice(b.dev_id); b.clear(); if(keep>=0) cudaSetDevice(keep); }
    b.dev_id=device;
    if(!b.stream && cudaStreamCreateWithFlags(&b.stream,cudaStreamNonBlocking)!=cudaSuccess) {
        (void)cudaGetLastError(); for(int i : valid_idx) status[i]=1; return failures();
    }
    if(!WexCudaWnr4I4Buf::grow_host(b.hrec,b.hrec_cap,rec_bytes?rec_bytes:256u) ||
       !WexCudaWnr4I4Buf::grow_dev(b.drec,b.drec_cap,rec_bytes?rec_bytes:256u) ||
       !WexCudaWnr4I4Buf::grow_dev(b.draw,b.draw_cap,raw_bytes?raw_bytes:256u) ||
       !WexCudaWnr4I4Buf::grow_host(b.hraw,b.hraw_cap,raw_bytes?raw_bytes:256u) ||
       !WexCudaWnr4I4Buf::grow_dev(b.derr,b.derr_cap,valid_idx.size()) ||
       !WexCudaWnr4I4Buf::grow_host(b.herr,b.herr_cap,valid_idx.size())) {
        for(int i : valid_idx) status[i]=1;
        return failures();
    }
    b.by_sub[0].clear(); b.by_sub[1].clear(); b.jobs.clear(); b.copies.clear();
    for(size_t j=0;j<valid_idx.size();j++) {
        int i=valid_idx[j];
        std::memcpy(b.hrec+rec_at[(size_t)i],records[i],totals[i]);
        if(wnr4_gg_cuda_plan(&g,hmodel,records[i],totals[i],owners[i],b.drec+rec_at[(size_t)i],(uint32_t)j,
                             b.draw+raw_at[(size_t)i],b.by_sub,b.copies)) status[i]=-1;
    }
    const uint32_t W=wnr4_gg_cuda_jobs(b.by_sub,b.jobs);
    bool stream_active=false;
    cudaError_t err=cudaMemcpyAsync(b.drec,b.hrec,rec_bytes,cudaMemcpyHostToDevice,b.stream);
    if(err==cudaSuccess) stream_active=true;
    if(err==cudaSuccess) err=cudaMemsetAsync(b.derr,0,4u*valid_idx.size(),b.stream);
    if(err==cudaSuccess && !b.jobs.empty()) {
        if(!WexCudaWnr4I4Buf::grow_dev(b.djob,b.djob_cap,b.jobs.size()) ||
           !WexCudaWnr4I4Buf::grow_host(b.hjob,b.hjob_cap,b.jobs.size())) err=cudaErrorMemoryAllocation;
        else {
            std::memcpy(b.hjob,b.jobs.data(),sizeof(Wnr4GgCudaJob)*b.jobs.size());
            err=cudaMemcpyAsync(b.djob,b.hjob,sizeof(Wnr4GgCudaJob)*b.jobs.size(),cudaMemcpyHostToDevice,b.stream);
            if(err==cudaSuccess) err=wnr4_gg_cuda_launch(dtab,hmodel->id,b.djob,(uint32_t)b.jobs.size(),W,b.derr,b.stream);
        }
    }
    if(err==cudaSuccess && !b.copies.empty()) {
        size_t max_b=0; for(auto &cp : b.copies) if(cp.bytes>max_b) max_b=cp.bytes;
        if(!WexCudaWnr4I4Buf::grow_dev(b.dcp,b.dcp_cap,b.copies.size()) ||
           !WexCudaWnr4I4Buf::grow_host(b.hcp,b.hcp_cap,b.copies.size())) err=cudaErrorMemoryAllocation;
        else {
            std::memcpy(b.hcp,b.copies.data(),sizeof(Wnr4GgCudaCopy)*b.copies.size());
            err=cudaMemcpyAsync(b.dcp,b.hcp,sizeof(Wnr4GgCudaCopy)*b.copies.size(),cudaMemcpyHostToDevice,b.stream);
            if(err==cudaSuccess) err=wnr4_gg_cuda_copy(b.dcp,(uint32_t)b.copies.size(),max_b,b.stream);
        }
    }
    if(err==cudaSuccess) err=cudaMemcpyAsync(b.herr,b.derr,4u*valid_idx.size(),cudaMemcpyDeviceToHost,b.stream);
    if(err==cudaSuccess) err=cudaMemcpyAsync(b.hraw,b.draw,raw_bytes,cudaMemcpyDeviceToHost,b.stream);
    if(stream_active) {
        cudaError_t se=cudaStreamSynchronize(b.stream);
        if(err==cudaSuccess) err=se;
    }
    if(err!=cudaSuccess) {
        (void)cudaGetLastError();
        for(int i : valid_idx) if(status[i]==2) status[i]=1;
        return failures();
    }
    for(size_t j=0;j<valid_idx.size();j++) {
        int i=valid_idx[j];
        if(status[i]!=2) continue;
        if(b.herr[j]) { status[i]=-1; continue; }
        std::memcpy(dst[i],b.hraw+raw_at[(size_t)i],(size_t)g.raw);
        status[i]=0;
    }
    return failures();
}

/* Host validation of a WNR2 record (entry->total_bytes at `record`, host
 * memory): -1 if invalid, 1 if its model is not registered, else 0. */
static int wex_cuda_nr2_prepare(const WexEntry *entry,const unsigned char *record,WexNr2Record &view,
                                WexCudaNr2Plan &plan) {
    if(wex_cuda_plan_nr2(entry,record,entry->total_bytes,&view,&plan)) return -1;
    return wex_cuda_nr2_registered(plan.model_id) ? 0 : 1;
}

/* Once per process: a WNR3 record was rejected by its integrity checks. */
static void wex_cuda_nr3_report(uint32_t error) {
    static std::atomic<int> reported{0};
    if((error & (WEX_CUDA_ERR_HASH|WEX_CUDA_ERR_CEIL|WEX_CUDA_ERR_CZ)) && !reported.exchange(1))
        std::fprintf(stderr,"[wex] WNR3 record failed its integrity check (error 0x%x); rejected\n",error);
}

/* Prepared record (host memory) -> workspace.device_raw on the current device.
 * `stream` only copies: the stream offsets, then the record in two pieces,
 * header + lengths + scale payload first (host-to-device copies share one
 * copy engine in submission order, so the small ones go first). `aux` runs
 * the kernels: kernel A as soon as the head is on the device, overlapping the
 * weight payload upload, then kernel B once all of it arrived. Then, with
 * `commit`, the commit kernel copies to the caller's device buffers only if no
 * stream failed; without it, device_raw goes back to host_raw (private).
 * (Measured alternatives were slower on Windows/WDDM: kernel B on `stream`
 * behind the upload, or the offsets uploaded on `aux`; every switch between
 * the copy engine and kernels costs ~15-35 us there.)
 * Returns 0, 1 (CUDA/resources unavailable) or -1 (a stream failed on the
 * device); every copy and kernel has completed when it returns. */
static int wex_cuda_nr2_decode(const WexEntry *entry,const unsigned char *record,const WexNr2Record &view,
                               const WexCudaNr2Plan &plan,WexCudaWorkspace &workspace,const WexCudaCommit *commit) {
    uint64_t raw,aligned;
    if(wex_entry_raw_sizes(entry,&raw,&aligned)) return -1;
    int device=-1;
    if(cudaGetDevice(&device)!=cudaSuccess) { (void)cudaGetLastError(); return 1; }
    /* a device destination (commit) never copies back: no page-locked host_raw */
    if(!workspace.ensure((size_t)aligned,(size_t)plan.streams+1u,4u,commit==nullptr) || !workspace.ensure_nr2()) {
        (void)cudaGetLastError(); return 1;
    }
    WexCudaNr2Tables tables;
    if(wex_cuda_nr2_tables(plan.model_id,device,workspace.stream,&tables)) return 1;
    cudaStream_t copy=workspace.stream,work=workspace.aux;
    WexCudaWaitOnExit copy_guard{copy},work_guard{work};
#define RUN_OK(call) do { if((call)!=cudaSuccess) { (void)cudaGetLastError(); return 1; } } while(0)
    wex_cuda_nr2_offsets(&view,&plan,workspace.host_offsets);
    RUN_OK(cudaMemcpyAsync(workspace.device_offsets,workspace.host_offsets,((size_t)plan.streams+1u)*4u,
                           cudaMemcpyHostToDevice,copy));
    RUN_OK(cudaMemcpyAsync(workspace.device_record,record,plan.weight_payload,cudaMemcpyHostToDevice,copy));
    RUN_OK(cudaEventRecord(workspace.head,copy));
    RUN_OK(cudaMemcpyAsync(workspace.device_record+plan.weight_payload,record+plan.weight_payload,
                           entry->total_bytes-plan.weight_payload,cudaMemcpyHostToDevice,copy));
    RUN_OK(cudaEventRecord(workspace.data,copy));
    RUN_OK(cudaStreamWaitEvent(work,workspace.head,0));
    RUN_OK(cudaMemsetAsync(workspace.device_error,0,4u,work));
    RUN_OK(wex_cuda_launch_nr2_scales(&plan,&tables,workspace.device_record,workspace.device_offsets,
                                      workspace.device_raw,workspace.device_error,work));
    RUN_OK(cudaStreamWaitEvent(work,workspace.data,0));
    RUN_OK(wex_cuda_launch_nr2_weights<WEX_CUDA_NR2_LOOKUP>(&plan,&tables,workspace.device_record,
           workspace.device_offsets,workspace.device_raw,workspace.device_error,work));
    if(commit) RUN_OK(wex_cuda_launch_commit(workspace.device_raw,commit,workspace.device_error,work));
    else if(plan.weight_base==entry->scale_bytes)
        RUN_OK(cudaMemcpyAsync(workspace.host_raw,workspace.device_raw,(size_t)raw,cudaMemcpyDeviceToHost,work));
    else {
        RUN_OK(cudaMemcpyAsync(workspace.host_raw,workspace.device_raw,entry->scale_bytes,cudaMemcpyDeviceToHost,work));
        RUN_OK(cudaMemcpyAsync(workspace.host_raw+entry->scale_bytes,workspace.device_raw+plan.weight_base,
                               entry->weight_bytes,cudaMemcpyDeviceToHost,work));
    }
    RUN_OK(cudaMemcpyAsync(workspace.host_error,workspace.device_error,4u,cudaMemcpyDeviceToHost,work));
    RUN_OK(cudaStreamSynchronize(work));
    RUN_OK(cudaStreamSynchronize(copy));   /* idle already: `work` waited for its last event */
#undef RUN_OK
    copy_guard.completed=work_guard.completed=true;
    wex_cuda_nr3_report(*workspace.host_error);
    return *workspace.host_error ? -1 : 0;
}

/* the single-record pools: to host (with page-locked host_raw) and to device */
static WexCudaPool<WexCudaSingle> &wex_cuda_host_pool() { static auto *pool=new WexCudaPool<WexCudaSingle>(); return *pool; }
static WexCudaPool<WexCudaSingle> &wex_cuda_device_pool() { static auto *pool=new WexCudaPool<WexCudaSingle>(); return *pool; }

static int wex_cuda_nr2_to_host(const WexEntry *entry,unsigned char *slab,size_t slab_capacity) {
    uint64_t raw,aligned;
    if(wex_entry_raw_sizes(entry,&raw,&aligned) || aligned>slab_capacity) return -1;
    size_t offset=wex_record_read_offset(entry);
    if(!offset || offset>slab_capacity || entry->total_bytes>slab_capacity-offset) return -1;
    WexNr2Record view;
    WexCudaNr2Plan plan;
    int status=wex_cuda_nr2_prepare(entry,slab+offset,view,plan);
    if(status) return status;
    WexCudaLease<WexCudaSingle> lease(wex_cuda_host_pool());
    if(!lease.w) return 1;
    /* the record is fully uploaded before the decoded slab comes back */
    status=wex_cuda_nr2_decode(entry,slab+offset,view,plan,lease.w->workspace,nullptr);
    if(status) return status;
    std::memcpy(slab,lease.w->workspace.host_raw,(size_t)raw);
    return 0;
}

WEX_CUDA_EXPORT unsigned int wex_cuda_helper_abi(void) { return 1u; }

WEX_CUDA_EXPORT int wex_cuda_decode_to_host(const WexEntry *entry,
    unsigned char *slab,size_t slab_capacity) {
    if(entry && slab && wex_entry_is_wnr4(entry)) {
        uint64_t raw=0,aligned=0;
        size_t offset=wex_record_read_offset(entry);
        if(wex_entry_raw_sizes(entry,&raw,&aligned) || aligned>slab_capacity || !offset || offset>slab_capacity ||
           entry->total_bytes>slab_capacity-offset) return -1;
        int device=0;
        if(cudaGetDevice(&device)!=cudaSuccess) { (void)cudaGetLastError(); device=0; }
        const unsigned char *rec=slab+offset;
        unsigned char *dst=slab;
        int st=-1;
        wex_cuda_wnr4_batch(1,&entry,&rec,device,nullptr,nullptr,&dst,&st,false);
        return st;
    }
    if(entry && slab && wex_entry_nr_model(entry)) return wex_cuda_nr2_to_host(entry,slab,slab_capacity);
    uint64_t raw,aligned;
    WexNeuralRans view;
    if(!entry || !slab || entry->flags!=WEX_ENTRY_NEURAL_RANS ||
       wex_entry_raw_sizes(entry,&raw,&aligned) || aligned>slab_capacity || entry->scale_bytes%16u ||
       entry->total_bytes>=aligned) return -1;
    size_t offset=(size_t)(aligned-entry->total_bytes);
    if(wex_nr_parse(slab+offset,entry->total_bytes,entry->weight_bytes,&view) ||
       wex_unpack_scale_tiles(view.scales,view.scale_encoded,nullptr,entry->scale_bytes)) return -1;
    WexCudaLease<WexCudaSingle> lease(wex_cuda_host_pool());
    if(!lease.w) return 1;
    WexCudaWorkspace &workspace=lease.w->workspace;
    size_t tiles=((size_t)entry->scale_bytes+255u)/256u;
    size_t lut_bytes=(size_t)view.classes*(view.scale_only?1u:17u)*WEX_CUDA_NR_LUT_SLOTS*4u;
    if(!workspace.ensure((size_t)aligned,tiles,lut_bytes)) { (void)cudaGetLastError(); return 1; }
    if(wex_cuda_neural_tile_offsets(&view,entry->scale_bytes,workspace.host_offsets,tiles)) return -1;
    WexCudaWaitOnExit guard{workspace.stream};
#define RUN_OK(call) do { if((call)!=cudaSuccess) { (void)cudaGetLastError(); return 1; } } while(0)
    /* The caller retains its slab until the stream is synchronized below.
     * CUDA can consume an already-registered cache slab directly, or stage a
     * pageable slab itself. Do not pin it here: the engine owns its lifetime.
     * Device validation and D2H still finish in private scratch before commit. */
    RUN_OK(cudaMemcpyAsync(workspace.device_record,slab+offset,entry->total_bytes,cudaMemcpyHostToDevice,workspace.stream));
    RUN_OK(cudaMemcpyAsync(workspace.device_offsets,workspace.host_offsets,tiles*4u,cudaMemcpyHostToDevice,workspace.stream));
    RUN_OK(wex_cuda_launch_neural_rans(entry,&view,workspace.device_record,workspace.device_offsets,
                                      workspace.device_raw,workspace.lut,workspace.device_error,workspace.stream));
    RUN_OK(cudaMemcpyAsync(workspace.host_error,workspace.device_error,4u,cudaMemcpyDeviceToHost,workspace.stream));
    RUN_OK(cudaMemcpyAsync(workspace.host_raw,workspace.device_raw,(size_t)raw,cudaMemcpyDeviceToHost,workspace.stream));
    RUN_OK(cudaStreamSynchronize(workspace.stream)); guard.completed=true;
#undef RUN_OK
    if(*workspace.host_error) return -1;
    std::memcpy(slab,workspace.host_raw,(size_t)raw);
    return 0;
}

#define WEX_CUDA_FEATURE_DEVICE   1u
#define WEX_CUDA_FEATURE_REGISTER 2u
#define WEX_CUDA_FEATURE_NR2      4u
#define WEX_CUDA_FEATURE_BATCH    8u
#define WEX_CUDA_FEATURE_NR3      16u
#define WEX_CUDA_FEATURE_BATCH_HOST 32u
#define WEX_CUDA_FEATURE_WNR4     64u
#define WEX_CUDA_FEATURE_WNR4_I4  128u
#define WEX_CUDA_FEATURE_BATCH_HOST_SCRATCH 256u
#define WEX_CUDA_FEATURE_WNR4_GG  512u
#define WEX_CUDA_FEATURE_WNR4_I4_DEV 1024u
WEX_CUDA_EXPORT unsigned int wex_cuda_helper_features(void) {
    return WEX_CUDA_FEATURE_DEVICE | WEX_CUDA_FEATURE_REGISTER | WEX_CUDA_FEATURE_NR2 | WEX_CUDA_FEATURE_BATCH |
           WEX_CUDA_FEATURE_NR3 | WEX_CUDA_FEATURE_BATCH_HOST | WEX_CUDA_FEATURE_WNR4 | WEX_CUDA_FEATURE_WNR4_I4 |
           WEX_CUDA_FEATURE_BATCH_HOST_SCRATCH | WEX_CUDA_FEATURE_WNR4_GG | WEX_CUDA_FEATURE_WNR4_I4_DEV;
}

static int wex_cuda_nr2_to_device(const WexEntry *entry,const unsigned char *record,int device,
    unsigned char *const *dst_scale,unsigned char *const *dst_weight) {
    uint64_t raw,aligned;
    if(wex_entry_raw_sizes(entry,&raw,&aligned) || entry->total_bytes>=aligned) return -1;
    for(int m=0;m<3;m++) if(!dst_scale[m] || !dst_weight[m]) return -1;
    WexNr2Record view;
    WexCudaNr2Plan plan;
    int status=wex_cuda_nr2_prepare(entry,record,view,plan);
    if(status) return status;
    if(cudaSetDevice(device)!=cudaSuccess) { (void)cudaGetLastError(); return 1; }
    /* the commit kernel writes the destination only when every stream decoded */
    WexCudaCommit commit;
    for(int m=0;m<3;m++) {
        commit.destination[m]=dst_scale[m];
        commit.source[m]=plan.scale_offset[m];
        commit.bytes[m]=(uint32_t)entry->scale_shapes[m][0]*entry->scale_shapes[m][1];
        commit.destination[3+m]=dst_weight[m];
        commit.source[3+m]=plan.weight_offset[m];
        commit.bytes[3+m]=(uint32_t)entry->weight_shapes[m][0]*entry->weight_shapes[m][1];
    }
    WexCudaLease<WexCudaSingle> lease(wex_cuda_device_pool());
    if(!lease.w) return 1;
    return wex_cuda_nr2_decode(entry,record,view,plan,lease.w->workspace,&commit);
}

/* Reconstruct a Neural-rANS record straight into device memory that the caller
 * owns (for example the inference backend's expert mirror): matrix m's scales
 * go to dst_scale[m] and its weights to dst_weight[m], in the canonical WEX
 * layout of that matrix. The compressed record is read from host memory
 * (entry->total_bytes, page-locked for full speed). Pointers from another CUDA
 * runtime of the same process are valid: both use the device's primary context.
 * The destination is written only after the decode reported no error, and the
 * call returns after every copy completed, so the caller may use the buffers
 * on any stream. Returns 0, 1 when CUDA/resources are unavailable, -1 when the
 * input is invalid (the destination is then untouched). WNR2 records (with
 * WEX_CUDA_FEATURE_NR2) need their model registered first, else 1; their
 * destination is written by a device-side commit that runs only if every
 * stream decoded (so a CUDA failure reported after that commit, returning 1,
 * leaves correct data there, never partial or corrupt data). */
WEX_CUDA_EXPORT int wex_cuda_decode_to_device(const WexEntry *entry,
    const unsigned char *record,int device,unsigned char *const *dst_scale,unsigned char *const *dst_weight) {
    if(entry && record && dst_scale && dst_weight && wex_entry_is_wnr4(entry)) {
        int st=-1;
        wex_cuda_wnr4_batch(1,&entry,&record,device,dst_scale,dst_weight,nullptr,&st);
        return st;
    }
    if(entry && record && dst_scale && dst_weight && wex_entry_nr_model(entry))
        return wex_cuda_nr2_to_device(entry,record,device,dst_scale,dst_weight);
    uint64_t raw,aligned;
    WexNeuralRans view;
    if(!entry || !record || !dst_scale || !dst_weight || entry->flags!=WEX_ENTRY_NEURAL_RANS ||
       wex_entry_raw_sizes(entry,&raw,&aligned) || entry->scale_bytes%16u || entry->total_bytes>=aligned) return -1;
    for(int m=0;m<3;m++) if(!dst_scale[m] || !dst_weight[m]) return -1;
    if(wex_nr_parse(record,entry->total_bytes,entry->weight_bytes,&view) ||
       wex_unpack_scale_tiles(view.scales,view.scale_encoded,nullptr,entry->scale_bytes)) return -1;
    if(cudaSetDevice(device)!=cudaSuccess) { (void)cudaGetLastError(); return 1; }
    WexCudaLease<WexCudaSingle> lease(wex_cuda_device_pool());
    if(!lease.w) return 1;
    WexCudaWorkspace &workspace=lease.w->workspace;
    size_t tiles=((size_t)entry->scale_bytes+255u)/256u;
    size_t lut_bytes=(size_t)view.classes*(view.scale_only?1u:17u)*WEX_CUDA_NR_LUT_SLOTS*4u;
    if(!workspace.ensure((size_t)aligned,tiles,lut_bytes,false)) { (void)cudaGetLastError(); return 1; }
    if(wex_cuda_neural_tile_offsets(&view,entry->scale_bytes,workspace.host_offsets,tiles)) return -1;
    WexCudaWaitOnExit guard{workspace.stream};
#define RUN_OK(call) do { if((call)!=cudaSuccess) { (void)cudaGetLastError(); return 1; } } while(0)
    /* The caller retains nothing: workspace.device_record holds `record`. */
    RUN_OK(cudaMemcpyAsync(workspace.device_record,record,entry->total_bytes,cudaMemcpyHostToDevice,workspace.stream));
    RUN_OK(cudaMemcpyAsync(workspace.device_offsets,workspace.host_offsets,tiles*4u,cudaMemcpyHostToDevice,workspace.stream));
    RUN_OK(wex_cuda_launch_neural_rans(entry,&view,workspace.device_record,workspace.device_offsets,
                                      workspace.device_raw,workspace.lut,workspace.device_error,workspace.stream));
    RUN_OK(cudaMemcpyAsync(workspace.host_error,workspace.device_error,4u,cudaMemcpyDeviceToHost,workspace.stream));
    RUN_OK(cudaStreamSynchronize(workspace.stream));
    if(*workspace.host_error) { guard.completed=true; return -1; }
    for(int m=0;m<3;m++) {
        size_t scale_bytes=(size_t)entry->scale_shapes[m][0]*entry->scale_shapes[m][1];
        size_t weight_bytes=(size_t)entry->weight_shapes[m][0]*entry->weight_shapes[m][1];
        RUN_OK(cudaMemcpyAsync(dst_scale[m],workspace.device_raw+entry->scale_offsets[m],scale_bytes,
                               cudaMemcpyDeviceToDevice,workspace.stream));
        RUN_OK(cudaMemcpyAsync(dst_weight[m],workspace.device_raw+entry->weight_offsets[m],weight_bytes,
                               cudaMemcpyDeviceToDevice,workspace.stream));
    }
    RUN_OK(cudaStreamSynchronize(workspace.stream)); guard.completed=true;
#undef RUN_OK
    return 0;
}

/* device_raw (plan layout) -> the canonical raw slab at host dst, on `work` */
static cudaError_t wex_cuda_copy_back(const WexEntry *entry,const WexCudaNr2Plan &plan,const unsigned char *device_raw,
                                      unsigned char *dst,cudaStream_t work) {
    if(plan.weight_base==entry->scale_bytes)
        return cudaMemcpyAsync(dst,device_raw,(size_t)entry->scale_bytes+entry->weight_bytes,cudaMemcpyDeviceToHost,work);
    cudaError_t e=cudaMemcpyAsync(dst,device_raw,entry->scale_bytes,cudaMemcpyDeviceToHost,work);
    return e!=cudaSuccess ? e : cudaMemcpyAsync(dst+entry->scale_bytes,device_raw+plan.weight_base,entry->weight_bytes,
                                                cudaMemcpyDeviceToHost,work);
}

/* ---- batched WNR2 device decode (WEX_CUDA_FEATURE_BATCH) -------------------
 * One call for a layer's misses instead of one per expert. Records spread over
 * up to WEX_CUDA_BATCH_LANES lanes, each a device workspace with its own copy
 * stream (`stream`) and kernel stream (`aux`); every copy and kernel is queued
 * first and the host waits once at the end, so uploads overlap other lanes'
 * kernels. A lane's next record waits for event `consumed` (the lane's
 * previous kernels no longer read device_record/device_offsets). Per-record
 * offsets and error words live in page-locked scratch that outlives the call's
 * queued copies. Measured on an RTX 5090 (lab/wex-prod-20261105): 0.28-0.30
 * ms per 11 MiB record at 6-8 records, against ~1.0 ms per single call. */
#define WEX_CUDA_BATCH_LANES 8
struct WexCudaBatchHost {
    uint32_t *offsets=nullptr,*errors=nullptr;
    size_t offset_cap=0,error_cap=0;
    ~WexCudaBatchHost() { if(offsets) cudaFreeHost(offsets); if(errors) cudaFreeHost(errors); }
    static bool grow(uint32_t *&p,size_t &cap,size_t want) {
        if(want<=cap) return true;
        if(p) cudaFreeHost(p);   /* the previous call synchronized every copy that read it */
        p=nullptr; cap=0;
        if(cudaMallocHost((void**)&p,want*4u)!=cudaSuccess) { (void)cudaGetLastError(); p=nullptr; return false; }
        cap=want;
        return true;
    }
};
/* one batch call's lanes and page-locked scratch, from a pool like the single workspaces */
struct WexCudaBatchSet {
    WexCudaWorkspace lanes[WEX_CUDA_BATCH_LANES];
    WexCudaBatchHost host;
    int device() const { return lanes[0].device; }
};
static WexCudaPool<WexCudaBatchSet> &wex_cuda_batch_pool() { static auto *pool=new WexCudaPool<WexCudaBatchSet>(); return *pool; }

/* n WNR2 records (host memory, page-locked for full speed) to their caller-
 * owned device buffers: record i's matrix m goes to dst_scale[3*i+m] and
 * dst_weight[3*i+m]. status[i] on return: 0 decoded and written; -1 invalid
 * record or destination (untouched); 1 CUDA/resources unavailable or model not
 * registered (the destination then holds correct data or is untouched, never a
 * partial write: the device-side commit runs only after a clean decode).
 * Every copy and kernel has completed when the call returns. Returns the
 * number of records whose status is not 0.
 * With dst_host (and no dst_scale/dst_weight): record i's raw slab goes to the
 * host buffer dst_host[i] instead, copied back only once its error word is 0. */
static int wex_cuda_batch(int n,const WexEntry *const *entries,const unsigned char *const *records,int device,
    unsigned char *const *dst_scale,unsigned char *const *dst_weight,unsigned char *const *dst_host,int *status,
    bool scratch_dst=false) {
    if(n<=0) return 0;
    if(!entries || !records || !(dst_host || (dst_scale && dst_weight)) || !status) return n;
    for(int i=0;i<n;i++) if(entries[i] && wex_entry_is_wnr4(entries[i]))
        return wex_cuda_wnr4_batch(n,entries,records,device,dst_scale,dst_weight,dst_host,status,scratch_dst);
    const int PENDING=2;
    std::vector<WexNr2Record> views((size_t)n);
    std::vector<WexCudaNr2Plan> plans((size_t)n);
    std::vector<size_t> offset_at((size_t)n,0);
    size_t offsets=0,max_aligned=0,max_streams=0;
    int pending=0;
    for(int i=0;i<n;i++) {
        status[i]=-1;
        const WexEntry *entry=entries[i];
        uint64_t raw,aligned;
        if(!entry || !records[i] || !wex_entry_nr_model(entry) ||
           wex_entry_raw_sizes(entry,&raw,&aligned) || entry->total_bytes>=aligned) continue;
        bool targets=dst_host ? dst_host[i]!=nullptr : true;
        if(!dst_host) for(int m=0;m<3;m++) if(!dst_scale[3*i+m] || !dst_weight[3*i+m]) targets=false;
        if(!targets) continue;
        int prepared=wex_cuda_nr2_prepare(entry,records[i],views[(size_t)i],plans[(size_t)i]);
        if(prepared) { status[i]=prepared; continue; }
        status[i]=PENDING; pending++;
        offset_at[(size_t)i]=offsets;
        offsets+=(size_t)plans[(size_t)i].streams+1u;
        if((size_t)aligned>max_aligned) max_aligned=(size_t)aligned;
        if((size_t)plans[(size_t)i].streams+1u>max_streams) max_streams=(size_t)plans[(size_t)i].streams+1u;
    }
    auto finish=[&](int value) { for(int i=0;i<n;i++) if(status[i]==PENDING) status[i]=value; };
    auto failures=[&] { int bad=0; for(int i=0;i<n;i++) bad+=status[i]!=0; return bad; };
    if(!pending) return failures();
    if(cudaSetDevice(device)!=cudaSuccess) { (void)cudaGetLastError(); finish(1); return failures(); }
    WexCudaLease<WexCudaBatchSet> lease(wex_cuda_batch_pool());
    if(!lease.w) { finish(1); return failures(); }
    WexCudaBatchHost &host=lease.w->host;
    WexCudaWorkspace *lane=lease.w->lanes;
    const int lanes=pending<WEX_CUDA_BATCH_LANES ? pending : WEX_CUDA_BATCH_LANES;
    if(!WexCudaBatchHost::grow(host.offsets,host.offset_cap,offsets) ||
       !WexCudaBatchHost::grow(host.errors,host.error_cap,(size_t)n)) { finish(1); return failures(); }
    for(int l=0;l<lanes;l++)
        if(!lane[l].ensure(max_aligned,max_streams,4u,false) || !lane[l].ensure_nr2()) {
            (void)cudaGetLastError(); finish(1); return failures();
        }
    /* record i's upload and kernels on lane w (and, for device destinations, its
     * commit), then its error word; 0 = queued or refused before queueing (status
     * set), -1 = a CUDA call failed: the lane's order is unknown */
    auto queue=[&](int i,WexCudaWorkspace &w)->int {
        const WexEntry *entry=entries[i];
        const WexCudaNr2Plan &plan=plans[(size_t)i];
        WexCudaNr2Tables tables;
        if(wex_cuda_nr2_tables(plan.model_id,device,w.stream,&tables)) { status[i]=1; return 0; }
        uint32_t *host_offsets=host.offsets+offset_at[(size_t)i];
        wex_cuda_nr2_offsets(&views[(size_t)i],&plan,host_offsets);
        WexCudaCommit commit;
        for(int m=0;m<3 && !dst_host;m++) {
            commit.destination[m]=dst_scale[3*i+m];
            commit.source[m]=plan.scale_offset[m];
            commit.bytes[m]=(uint32_t)entry->scale_shapes[m][0]*entry->scale_shapes[m][1];
            commit.destination[3+m]=dst_weight[3*i+m];
            commit.source[3+m]=plan.weight_offset[m];
            commit.bytes[3+m]=(uint32_t)entry->weight_shapes[m][0]*entry->weight_shapes[m][1];
        }
        cudaStream_t copy=w.stream,work=w.aux;
        const unsigned char *record=records[i];
        if(cudaStreamWaitEvent(copy,w.consumed,0)!=cudaSuccess ||
           cudaMemcpyAsync(w.device_offsets,host_offsets,((size_t)plan.streams+1u)*4u,cudaMemcpyHostToDevice,copy)!=cudaSuccess ||
           cudaMemcpyAsync(w.device_record,record,plan.weight_payload,cudaMemcpyHostToDevice,copy)!=cudaSuccess ||
           cudaEventRecord(w.head,copy)!=cudaSuccess ||
           cudaMemcpyAsync(w.device_record+plan.weight_payload,record+plan.weight_payload,
                           entry->total_bytes-plan.weight_payload,cudaMemcpyHostToDevice,copy)!=cudaSuccess ||
           cudaEventRecord(w.data,copy)!=cudaSuccess ||
           cudaStreamWaitEvent(work,w.head,0)!=cudaSuccess ||
           cudaMemsetAsync(w.device_error,0,4u,work)!=cudaSuccess ||
           wex_cuda_launch_nr2_scales(&plan,&tables,w.device_record,w.device_offsets,w.device_raw,w.device_error,work)!=cudaSuccess ||
           cudaStreamWaitEvent(work,w.data,0)!=cudaSuccess ||
           wex_cuda_launch_nr2_weights<WEX_CUDA_NR2_LOOKUP>(&plan,&tables,w.device_record,w.device_offsets,
                                                            w.device_raw,w.device_error,work)!=cudaSuccess ||
           cudaEventRecord(w.consumed,work)!=cudaSuccess ||
           (!dst_host && wex_cuda_launch_commit(w.device_raw,&commit,w.device_error,work)!=cudaSuccess) ||
           (dst_host && scratch_dst && wex_cuda_copy_back(entry,plan,w.device_raw,dst_host[i],work)!=cudaSuccess) ||
           cudaMemcpyAsync(host.errors+i,w.device_error,4u,cudaMemcpyDeviceToHost,work)!=cudaSuccess) {
            (void)cudaGetLastError();
            return -1;
        }
        return 0;
    };
    auto drain=[&](int count)->bool {   /* every queued copy and kernel of lanes 0..count-1 */
        bool clean=true;
        for(int l=0;l<count;l++) {
            if(cudaStreamSynchronize(lane[l].aux)!=cudaSuccess) clean=false;
            if(cudaStreamSynchronize(lane[l].stream)!=cudaSuccess) clean=false;
        }
        if(!clean) (void)cudaGetLastError();
        return clean;
    };
    /* a queued call that fails leaves the lane's order unknown: stop queueing,
     * wait for what is queued, and report it and the rest as unavailable */
    int broken_at=n;
    bool synced=true;
    if(!dst_host || scratch_dst) {
        /* device destinations (device-side gated commit) or caller-owned host scratch
         * destinations (overwrite allowed on error): queue everything and wait once */
        for(int i=0,k=0;i<n && broken_at==n;i++)
            if(status[i]==PENDING && queue(i,lane[k++%lanes])) broken_at=i;
        synced=drain(lanes);
        for(int i=0;i<n;i++)
            if(status[i]==PENDING) {
                status[i]=i>=broken_at || !synced ? 1 : host.errors[i] ? -1 : 0;
                if(status[i]==-1) wex_cuda_nr3_report(host.errors[i]);
            }
        return failures();
    }
    /* host destinations: no device-side step can gate a copy to host memory, so
     * the records go in rounds of one per lane: their decodes, one host wait for
     * their error words, then a copy back of only the records that decoded clean,
     * and a second wait. A refused record leaves dst[i] untouched, as every other
     * entry point does (WNR3-SPEC 4.7). Each copy back starts after its record's
     * whole upload and kernels, so dst[i] may overlap record i itself. */
    int round[WEX_CUDA_BATCH_LANES];
    for(int i=0;i<n && broken_at==n && synced;) {
        int used=0;
        for(;i<n && used<lanes;i++) {
            if(status[i]!=PENDING) continue;
            if(queue(i,lane[used])) { broken_at=i; break; }
            if(status[i]==PENDING) round[used++]=i;
        }
        if(!(synced=drain(used))) break;
        for(int r=0;r<used;r++) {
            const int j=round[r];
            if(host.errors[j]) { status[j]=-1; wex_cuda_nr3_report(host.errors[j]); continue; }
            if(wex_cuda_copy_back(entries[j],plans[(size_t)j],lane[r].device_raw,dst_host[j],lane[r].aux)!=cudaSuccess) {
                (void)cudaGetLastError();
                status[j]=1;   /* dst[j] may hold part of the copy: CUDA failed, the record did not */
                continue;
            }
            status[j]=-2;      /* copied back once the lanes drain */
        }
        bool copied=drain(used);
        for(int r=0;r<used;r++) if(status[round[r]]==-2) status[round[r]]=copied ? 0 : 1;
        synced=copied;
    }
    if(broken_at<n) drain(lanes);   /* the lane whose queue() failed may still hold copies and kernels */
    finish(1);   /* not queued: a CUDA failure stopped the call first */
    return failures();
}

WEX_CUDA_EXPORT int wex_cuda_decode_batch_to_device(int n,const WexEntry *const *entries,
    const unsigned char *const *records,int device,unsigned char *const *dst_scale,
    unsigned char *const *dst_weight,int *status) {
    if(!dst_scale || !dst_weight) return n>0 ? n : 0;
    return wex_cuda_batch(n,entries,records,device,dst_scale,dst_weight,nullptr,status);
}

/* WEX_CUDA_FEATURE_BATCH_HOST: n WNR2/WNR3 records (host memory, page-locked for
 * full speed) decoded on the GPU into caller host buffers: dst[i] receives
 * record i's raw slab (scale_bytes + weight_bytes, canonical WEX layout, as
 * wex_cuda_decode_to_host leaves at the slab start); dst[i] must not overlap any
 * OTHER record, but may overlap record i itself (a store that decodes in place,
 * the record in its slab's tail): the copy back starts only after the host saw
 * record i's error word, so after its whole upload and kernels -- keep that order
 * in any rework. dst[i] is best page-locked (wex_cuda_host_register).
 * status[i]: 0 decoded and written; -1 invalid record or a failed integrity
 * check, dst[i] untouched; 1 CUDA/resources unavailable or model not registered:
 * dst[i] untouched, except after a CUDA failure during the copy back itself,
 * which may leave part of a correct slab there (so a caller treats a slot whose
 * status is not 0 as empty). Every copy has completed when the call returns.
 * Returns the number of records whose status is not 0. */
WEX_CUDA_EXPORT int wex_cuda_decode_batch_to_host(int n,const WexEntry *const *entries,
    const unsigned char *const *records,int device,unsigned char *const *dst,int *status) {
    if(n<=0) return 0;
    if(!dst) { if(status) for(int i=0;i<n;i++) status[i]=-1; return n; }
    return wex_cuda_batch(n,entries,records,device,nullptr,nullptr,dst,status,false);
}

/* WEX_CUDA_FEATURE_BATCH_HOST_SCRATCH: like wex_cuda_decode_batch_to_host, but for
 * caller-owned temporary/scratch buffers where dst[i] may be overwritten when record i
 * fails (status[i] != 0) and dst[i] must not overlap any records[j]. Enqueues D2H right
 * after the decode kernel on the same stream to eliminate the intermediate host sync. */
WEX_CUDA_EXPORT int wex_cuda_decode_batch_to_host_scratch(int n,const WexEntry *const *entries,
    const unsigned char *const *records,int device,unsigned char *const *dst,int *status) {
    if(n<=0) return 0;
    if(!dst) { if(status) for(int i=0;i<n;i++) status[i]=-1; return n; }
    return wex_cuda_batch(n,entries,records,device,nullptr,nullptr,dst,status,true);
}

/* Page-lock a caller staging buffer for this helper's uploads (portable). */
WEX_CUDA_EXPORT int wex_cuda_host_register(void *pointer,size_t bytes) {
    if(!pointer || !bytes) return -1;
    if(cudaHostRegister(pointer,bytes,cudaHostRegisterPortable)!=cudaSuccess) { (void)cudaGetLastError(); return 1; }
    return 0;
}
WEX_CUDA_EXPORT int wex_cuda_host_unregister(void *pointer) {
    if(!pointer) return -1;
    if(cudaHostUnregister(pointer)!=cudaSuccess) { (void)cudaGetLastError(); return 1; }
    return 0;
}
