/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
#include "wex_decode.h"
#include "wex_fast_decode.h"
#include "third_party/wnr4/wnr4.h"
#include "third_party/wnr4/wnr4_i4.h"
#include "third_party/wnr4/wnr4_gg.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

/* Lazy, process-lifetime helper: no DLL probing for native/V2/palette records.
 * Keep the CPU reference available when CUDA or the optional DLL is absent.
 */
#ifdef _WIN32
typedef int (*WexCudaDecodeFn)(const WexEntry *, unsigned char *, size_t);
typedef unsigned int (*WexCudaAbiFn)(void);
typedef int (*WexCudaDeviceFn)(const WexEntry *, const unsigned char *, int, unsigned char *const *, unsigned char *const *);
typedef int (*WexCudaRegisterFn)(void *, size_t);
typedef int (*WexCudaUnregisterFn)(void *);
typedef int (*WexCudaModelFn)(const unsigned char *, size_t);
typedef int (*WexCudaBatchFn)(int, const WexEntry *const *, const unsigned char *const *, int,
                              unsigned char *const *, unsigned char *const *, int *);
static WexCudaBatchFn wex_cuda_batch_fn;     /* optional feature: a layer's WNR2 misses per call */
typedef int (*WexCudaBatchHostFn)(int, const WexEntry *const *, const unsigned char *const *, int,
                                  unsigned char *const *, int *);
static WexCudaBatchHostFn wex_cuda_batch_host_fn;   /* feature 32: a wave's records to host slabs */
static WexCudaBatchHostFn wex_cuda_batch_host_scratch_fn; /* feature 256: scratch batch to host (single sync) */
static WexCudaUnregisterFn wex_cuda_unregister_fn;
static WexCudaDecodeFn wex_cuda_decode_fn;
static WexCudaModelFn wex_cuda_model_fn;     /* optional feature: WNR2 records */
static WexCudaModelFn wex_cuda_wnr4_model_fn; /* optional feature: WNR4 records (feature 64) */
typedef int (*WexCudaWnr4I4BatchHostFn)(int, uint32_t, const uint32_t *, const uint32_t *, uint32_t,
                                        const unsigned char *const *, const size_t *, const uint32_t *,
                                        int, unsigned char *const *, int *);
typedef int (*WexCudaWnr4GgBatchHostFn)(int, uint32_t, const uint32_t *, const uint32_t *,
                                        const unsigned char *const *, const size_t *, const uint32_t *,
                                        int, unsigned char *const *, int *);
static WexCudaModelFn wex_cuda_wnr4_i4_model_fn; /* optional feature: WNR4-I4 records (feature 128) */
static WexCudaWnr4I4BatchHostFn wex_cuda_wnr4_i4_batch_host_fn;
static WexCudaWnr4I4BatchHostFn wex_cuda_wnr4_i4_batch_dev_fn; /* feature 1024: WNR4-I4 direct to device */
static WexCudaModelFn wex_cuda_wnr4_gg_model_fn; /* feature 512: WNR4-GG records */
static WexCudaWnr4GgBatchHostFn wex_cuda_wnr4_gg_batch_host_fn;
static WexCudaDeviceFn wex_cuda_device_fn;   /* optional feature: direct to VRAM */
static WexCudaRegisterFn wex_cuda_register_fn;
static int wex_cuda_nr3;                     /* helper feature 16: WNR3 records (codec 5) */
static int wex_cuda_nr4;                     /* helper feature 64: WNR4 records (codec 8) */
static int wex_cuda_nr4_i4;                  /* helper feature 128: WNR4-I4 records (codec 8, kind 3) */
static int wex_cuda_nr4_gg;                  /* helper feature 512: WNR4-GG records (codec 8, kind 2) */
static int wex_cuda_nr4_i4_dev;              /* helper feature 1024: WNR4-I4 direct to device */
static volatile LONG64 wex_cuda_device_successes;
static pthread_once_t wex_cuda_once = PTHREAD_ONCE_INIT;
static volatile LONG64 wex_cuda_successes;
static volatile LONG wex_cuda_failure_reported;
static void wex_cuda_initialize(void) {
    const char *configured = getenv("COLI_WEX_CUDA_LIB");
    char path[32768];
    HMODULE library;
    FARPROC symbol;
    WexCudaAbiFn abi = NULL;
    size_t length;
    if (configured && !strcmp(configured, "0")) return;
    if (configured && *configured) {
        length = strlen(configured);
        if (length >= sizeof(path)) return;
        memcpy(path, configured, length + 1u);
    } else {
        DWORD n = GetModuleFileNameA(NULL, path, (DWORD)sizeof(path));
        char *slash;
        if (!n || n >= sizeof(path)) return;
        slash = strrchr(path, '\\');
        if (!slash) return;
        length = (size_t)(slash - path) + 1u;
        if (length + sizeof("kaira_wex_cuda.dll") > sizeof(path)) return;
        memcpy(path + length, "kaira_wex_cuda.dll", sizeof("kaira_wex_cuda.dll"));
    }
    /* Restrict dependency lookup to the helper directory and Windows defaults. */
    library = LoadLibraryExA(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    if (!library) {
        fprintf(stderr, "[wex] Neural CUDA helper unavailable; using the CPU decoder.\n");
        return;
    }
    symbol = GetProcAddress(library, "wex_cuda_helper_abi");
    if (symbol) memcpy(&abi, &symbol, sizeof(abi));
    if (!abi || abi() != 1u) { FreeLibrary(library); return; }
    symbol = GetProcAddress(library, "wex_cuda_decode_to_host");
    if (symbol) memcpy(&wex_cuda_decode_fn, &symbol, sizeof(wex_cuda_decode_fn));
    if (!wex_cuda_decode_fn) { FreeLibrary(library); return; }
    {
        WexCudaAbiFn features = NULL;
        symbol = GetProcAddress(library, "wex_cuda_helper_features");
        if (symbol) memcpy(&features, &symbol, sizeof(features));
        if (features && (features() & 1u)) {
            symbol = GetProcAddress(library, "wex_cuda_decode_to_device");
            if (symbol) memcpy(&wex_cuda_device_fn, &symbol, sizeof(wex_cuda_device_fn));
        }
        if (features && (features() & 2u)) {
            symbol = GetProcAddress(library, "wex_cuda_host_register");
            if (symbol) memcpy(&wex_cuda_register_fn, &symbol, sizeof(wex_cuda_register_fn));
            symbol = GetProcAddress(library, "wex_cuda_host_unregister");
            if (symbol) memcpy(&wex_cuda_unregister_fn, &symbol, sizeof(wex_cuda_unregister_fn));
        }
        if (features && (features() & 4u)) {
            symbol = GetProcAddress(library, "wex_cuda_register_model");
            if (symbol) memcpy(&wex_cuda_model_fn, &symbol, sizeof(wex_cuda_model_fn));
        }
        if (features && (features() & 8u)) {
            symbol = GetProcAddress(library, "wex_cuda_decode_batch_to_device");
            if (symbol) memcpy(&wex_cuda_batch_fn, &symbol, sizeof(wex_cuda_batch_fn));
        }
        wex_cuda_nr3 = features && (features() & 16u);
        if (features && (features() & 32u)) {
            symbol = GetProcAddress(library, "wex_cuda_decode_batch_to_host");
            if (symbol) memcpy(&wex_cuda_batch_host_fn, &symbol, sizeof(wex_cuda_batch_host_fn));
        }
        wex_cuda_nr4 = features && (features() & 64u);
        if (wex_cuda_nr4) {
            symbol = GetProcAddress(library, "wex_cuda_register_wnr4_model");
            if (symbol) memcpy(&wex_cuda_wnr4_model_fn, &symbol, sizeof(wex_cuda_wnr4_model_fn));
            if (!wex_cuda_wnr4_model_fn) wex_cuda_nr4 = 0;
        }
        wex_cuda_nr4_i4 = features && (features() & 128u);
        if (wex_cuda_nr4_i4) {
            symbol = GetProcAddress(library, "wex_cuda_register_wnr4_i4_model");
            if (symbol) memcpy(&wex_cuda_wnr4_i4_model_fn, &symbol, sizeof(wex_cuda_wnr4_i4_model_fn));
            symbol = GetProcAddress(library, "wex_cuda_decode_wnr4_i4_batch_to_host");
            if (symbol) memcpy(&wex_cuda_wnr4_i4_batch_host_fn, &symbol, sizeof(wex_cuda_wnr4_i4_batch_host_fn));
            if (!wex_cuda_wnr4_i4_model_fn || !wex_cuda_wnr4_i4_batch_host_fn) wex_cuda_nr4_i4 = 0;
        }
        if (features && (features() & 256u)) {
            symbol = GetProcAddress(library, "wex_cuda_decode_batch_to_host_scratch");
            if (symbol) memcpy(&wex_cuda_batch_host_scratch_fn, &symbol, sizeof(wex_cuda_batch_host_scratch_fn));
        }
        wex_cuda_nr4_gg = features && (features() & 512u);
        if (wex_cuda_nr4_gg) {
            symbol = GetProcAddress(library, "wex_cuda_register_wnr4_gg_model");
            if (symbol) memcpy(&wex_cuda_wnr4_gg_model_fn, &symbol, sizeof(wex_cuda_wnr4_gg_model_fn));
            symbol = GetProcAddress(library, "wex_cuda_decode_wnr4_gg_batch_to_host");
            if (symbol) memcpy(&wex_cuda_wnr4_gg_batch_host_fn, &symbol, sizeof(wex_cuda_wnr4_gg_batch_host_fn));
            if (!wex_cuda_wnr4_gg_model_fn || !wex_cuda_wnr4_gg_batch_host_fn) wex_cuda_nr4_gg = 0;
        }
        if (wex_cuda_nr4_i4 && features && (features() & 1024u)) {
            symbol = GetProcAddress(library, "wex_cuda_decode_wnr4_i4_batch_to_device");
            if (symbol) memcpy(&wex_cuda_wnr4_i4_batch_dev_fn, &symbol, sizeof(wex_cuda_wnr4_i4_batch_dev_fn));
            if (wex_cuda_wnr4_i4_batch_dev_fn) wex_cuda_nr4_i4_dev = 1;
        }
    }
    /* The helper's pools own CUDA buffers for the life of the process; retain it until exit. */
    fprintf(stderr, "[wex] Neural CUDA reconstruction enabled: %s\n", path);
}
#endif

/* WNR2 model registry: a few containers per process at most, never freed, so
 * a found pointer stays valid without holding the lock. */
#define WEX_NR2_MAX_MODELS 16
static pthread_mutex_t wex_nr2_mutex = PTHREAD_MUTEX_INITIALIZER;
static WexNr2Model wex_nr2_models[WEX_NR2_MAX_MODELS];
static int wex_nr2_model_count;
/* The fast CPU decoder's tables of each model (wex_fast_decode.h, 224 KiB), built when the model
 * is added and the CPU has the decoder's SIMD kernel; NULL: that model's records use the reference. */
static WexFastModel *wex_fast_models[WEX_NR2_MAX_MODELS];
#ifdef _WIN32
static int wex_nr2_helper_ids[WEX_NR2_MAX_MODELS];   /* registered with the helper too */
#endif

int coli_wex_register_model(const unsigned char *blob, size_t bytes, uint32_t *id) {
    WexNr2Model probe;
    int i, index = -1, result = 0;
    if (wex_nr2_model_open(blob, bytes, &probe)) return -1;
    pthread_mutex_lock(&wex_nr2_mutex);
    for (i = 0; i < wex_nr2_model_count; i++)
        if (wex_nr2_models[i].id == probe.id) {
            if (memcmp(wex_nr2_models[i].blob, blob, bytes)) result = -1;   /* hash collision */
            index = i;
            break;
        }
    if (index < 0 && !result) {
        unsigned char *copy = wex_nr2_model_count < WEX_NR2_MAX_MODELS ? malloc(bytes) : NULL;
        if (!copy) result = -1;
        else {
            memcpy(copy, blob, bytes);
            index = wex_nr2_model_count;
            if (wex_nr2_model_open(copy, bytes, &wex_nr2_models[index])) { free(copy); result = -1; }
            else {
                if (wexf_cpu_simd() && (wex_fast_models[index] = (WexFastModel *)malloc(sizeof(WexFastModel))))
                    wex_fast_model_init(wex_fast_models[index], &wex_nr2_models[index]);
#ifdef _WIN32
                pthread_once(&wex_cuda_once, wex_cuda_initialize);
                if (wex_cuda_model_fn)
                    wex_nr2_helper_ids[index] = !wex_cuda_model_fn(wex_nr2_models[index].blob, bytes);
#endif
                __atomic_store_n(&wex_nr2_model_count, index + 1, __ATOMIC_RELEASE);
            }
        }
    }
#ifdef _WIN32
    if (!result && index >= 0 && index < wex_nr2_model_count) {
        pthread_once(&wex_cuda_once, wex_cuda_initialize);
        if (wex_cuda_model_fn && !__atomic_load_n(&wex_nr2_helper_ids[index], __ATOMIC_ACQUIRE))
            __atomic_store_n(&wex_nr2_helper_ids[index], !wex_cuda_model_fn(wex_nr2_models[index].blob, bytes), __ATOMIC_RELEASE);
    }
#endif
    pthread_mutex_unlock(&wex_nr2_mutex);
    if (!result && id) *id = probe.id;
    return result;
}

static const WexNr2Model *wex_nr2_find(uint32_t id, int *in_helper) {
    int n = __atomic_load_n(&wex_nr2_model_count, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (wex_nr2_models[i].id == id) {
#ifdef _WIN32
            if (in_helper) *in_helper = __atomic_load_n(&wex_nr2_helper_ids[i], __ATOMIC_ACQUIRE);
#else
            (void)in_helper;
#endif
            return &wex_nr2_models[i];
        }
    return NULL;
}

int coli_wex_cuda_nr2_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_model_fn != NULL;
#else
    return 0;
#endif
}

int coli_wex_cuda_nr3_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_model_fn != NULL && wex_cuda_nr3;
#else
    return 0;
#endif
}

/* WNR4 model registry: same lifetime as WNR2. */
#define WEX_NR4_MAX_MODELS 16
static pthread_mutex_t wex_wnr4_mutex = PTHREAD_MUTEX_INITIALIZER;
static Wnr4Model wex_wnr4_models[WEX_NR4_MAX_MODELS];
static unsigned char *wex_wnr4_blobs[WEX_NR4_MAX_MODELS];
static size_t wex_wnr4_blob_bytes[WEX_NR4_MAX_MODELS];
static int wex_wnr4_model_count;
#ifdef _WIN32
static int wex_wnr4_helper_ids[WEX_NR4_MAX_MODELS];
#endif

int coli_wex_register_wnr4_model(const unsigned char *blob, size_t bytes, uint32_t *id) {
    Wnr4Model probe;
    int i, index = -1, result = 0;
    if (!blob || wnr4_model_open(blob, bytes, &probe) ||
        (probe.kind != WNR4_KIND_MX && probe.kind != WNR4_KIND_NV)) return -1;
    pthread_mutex_lock(&wex_wnr4_mutex);
    for (i = 0; i < wex_wnr4_model_count; i++)
        if (wex_wnr4_models[i].id == probe.id) {
            if (wex_wnr4_blob_bytes[i] != bytes || memcmp(wex_wnr4_blobs[i], blob, bytes)) result = -1;
            index = i;
            break;
        }
    if (index < 0 && !result) {
        unsigned char *copy = wex_wnr4_model_count < WEX_NR4_MAX_MODELS ? (unsigned char *)malloc(bytes) : NULL;
        if (!copy) result = -1;
        else {
            memcpy(copy, blob, bytes);
            index = wex_wnr4_model_count;
            if (wnr4_model_open(copy, bytes, &wex_wnr4_models[index])) { free(copy); result = -1; }
            else {
                wex_wnr4_blobs[index] = copy;
                wex_wnr4_blob_bytes[index] = bytes;
#ifdef _WIN32
                pthread_once(&wex_cuda_once, wex_cuda_initialize);
                if (wex_cuda_wnr4_model_fn)
                    wex_wnr4_helper_ids[index] = !wex_cuda_wnr4_model_fn(wex_wnr4_blobs[index], wex_wnr4_blob_bytes[index]);
#endif
                __atomic_store_n(&wex_wnr4_model_count, index + 1, __ATOMIC_RELEASE);
            }
        }
    }
#ifdef _WIN32
    if (!result && index >= 0 && index < wex_wnr4_model_count) {
        pthread_once(&wex_cuda_once, wex_cuda_initialize);
        if (wex_cuda_wnr4_model_fn && !__atomic_load_n(&wex_wnr4_helper_ids[index], __ATOMIC_ACQUIRE))
            __atomic_store_n(&wex_wnr4_helper_ids[index], !wex_cuda_wnr4_model_fn(wex_wnr4_blobs[index], wex_wnr4_blob_bytes[index]), __ATOMIC_RELEASE);
    }
#endif
    pthread_mutex_unlock(&wex_wnr4_mutex);
    wnr4_model_free(&probe);
    if (!result && id) *id = probe.id;
    return result;
}

static const Wnr4Model *wex_wnr4_find(uint32_t id, int *in_helper) {
    int n = __atomic_load_n(&wex_wnr4_model_count, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (wex_wnr4_models[i].id == id) {
#ifdef _WIN32
            if (in_helper) *in_helper = __atomic_load_n(&wex_wnr4_helper_ids[i], __ATOMIC_ACQUIRE);
#else
            (void)in_helper;
#endif
            return &wex_wnr4_models[i];
        }
    return NULL;
}

static int wex_wnr4_geo_kind(const WexEntry *entry, uint32_t kind, Wnr4Geo *g) {
    uint32_t scount[3], scols[3], m;
    for (m = 0; m < 3u; m++) {
        scount[m] = (uint32_t)entry->scale_shapes[m][0] * entry->scale_shapes[m][1];
        scols[m] = entry->scale_shapes[m][1];
    }
    return wnr4_geo(g, kind, scount, scols, entry->scale_offsets, entry->weight_offsets);
}
static int wex_wnr4_geo(const WexEntry *entry, Wnr4Geo *g) {
    return wex_wnr4_geo_kind(entry, WNR4_KIND_MX, g);
}

int coli_wex_cuda_nr4_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_nr4 != 0;
#else
    return 0;
#endif
}

/* WNR4-I4 (codec 8, kind 3 = int4-g64) model registry: same lifetime as WNR4-MX. */
static pthread_mutex_t wex_wnr4_i4_mutex = PTHREAD_MUTEX_INITIALIZER;
static Wnr4I4Model wex_wnr4_i4_models[WEX_NR4_MAX_MODELS];
static unsigned char *wex_wnr4_i4_blobs[WEX_NR4_MAX_MODELS];
static size_t wex_wnr4_i4_blob_bytes[WEX_NR4_MAX_MODELS];
static int wex_wnr4_i4_model_count;
#ifdef _WIN32
static int wex_wnr4_i4_helper_ids[WEX_NR4_MAX_MODELS];
#endif

int coli_wex_register_wnr4_i4_model(const unsigned char *blob, size_t bytes, uint32_t *id) {
    Wnr4I4Model probe;
    int i, index = -1, result = 0;
    if (!blob || wnr4_i4_model_open(blob, bytes, &probe)) return -1;
    pthread_mutex_lock(&wex_wnr4_i4_mutex);
    for (i = 0; i < wex_wnr4_i4_model_count; i++)
        if (wex_wnr4_i4_models[i].id == probe.id) {
            if (wex_wnr4_i4_blob_bytes[i] != bytes || memcmp(wex_wnr4_i4_blobs[i], blob, bytes)) result = -1;
            index = i;
            break;
        }
    if (index < 0 && !result) {
        unsigned char *copy = wex_wnr4_i4_model_count < WEX_NR4_MAX_MODELS ? (unsigned char *)malloc(bytes) : NULL;
        if (!copy) result = -1;
        else {
            memcpy(copy, blob, bytes);
            index = wex_wnr4_i4_model_count;
            if (wnr4_i4_model_open(copy, bytes, &wex_wnr4_i4_models[index])) { free(copy); result = -1; }
            else {
                wex_wnr4_i4_blobs[index] = copy;
                wex_wnr4_i4_blob_bytes[index] = bytes;
#ifdef _WIN32
                pthread_once(&wex_cuda_once, wex_cuda_initialize);
                if (wex_cuda_wnr4_i4_model_fn)
                    wex_wnr4_i4_helper_ids[index] = !wex_cuda_wnr4_i4_model_fn(wex_wnr4_i4_blobs[index], wex_wnr4_i4_blob_bytes[index]);
#endif
                __atomic_store_n(&wex_wnr4_i4_model_count, index + 1, __ATOMIC_RELEASE);
            }
        }
    }
#ifdef _WIN32
    if (!result && index >= 0 && index < wex_wnr4_i4_model_count) {
        pthread_once(&wex_cuda_once, wex_cuda_initialize);
        if (wex_cuda_wnr4_i4_model_fn && !__atomic_load_n(&wex_wnr4_i4_helper_ids[index], __ATOMIC_ACQUIRE))
            __atomic_store_n(&wex_wnr4_i4_helper_ids[index], !wex_cuda_wnr4_i4_model_fn(wex_wnr4_i4_blobs[index], wex_wnr4_i4_blob_bytes[index]), __ATOMIC_RELEASE);
    }
#endif
    pthread_mutex_unlock(&wex_wnr4_i4_mutex);
    wnr4_i4_model_free(&probe);
    if (!result && id) *id = probe.id;
    return result;
}

static const Wnr4I4Model *wex_wnr4_i4_find(uint32_t id, int *in_helper) {
    int n = __atomic_load_n(&wex_wnr4_i4_model_count, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (wex_wnr4_i4_models[i].id == id) {
#ifdef _WIN32
            if (in_helper) *in_helper = __atomic_load_n(&wex_wnr4_i4_helper_ids[i], __ATOMIC_ACQUIRE);
#else
            (void)in_helper;
#endif
            return &wex_wnr4_i4_models[i];
        }
    return NULL;
}

int coli_wex_cuda_nr4_i4_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_nr4_i4 != 0;
#else
    return 0;
#endif
}

int coli_wex_cuda_nr4_i4_device_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_nr4_i4_dev != 0;
#else
    return 0;
#endif
}

int coli_wex_decode_wnr4_i4_batch_to_device(int n, uint32_t nmat, const uint32_t *rows, const uint32_t *cols,
                                            uint32_t pairs, const unsigned char *const *records,
                                            const size_t *totals, const uint32_t *owners, int device,
                                            unsigned char *const *dst_dev, int *status) {
    int i;
    if (n <= 0) return 0;
    if (!status) return n;
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (wex_cuda_nr4_i4_dev && wex_cuda_wnr4_i4_batch_dev_fn) {
        int failed = wex_cuda_wnr4_i4_batch_dev_fn(n, nmat, rows, cols, pairs, records, totals, owners, device, dst_dev, status);
        for (i = 0; i < n; i++)
            if (!status[i]) InterlockedIncrement64(&wex_cuda_device_successes);
        return failed;
    }
#else
    (void)nmat; (void)rows; (void)cols; (void)pairs; (void)records; (void)totals; (void)owners; (void)device; (void)dst_dev;
#endif
    for (i = 0; i < n; i++) status[i] = 1;
    return n;
}

/* WNR4-GG (codec 8, kind 2 = GGUF Q2_0/IQ4_NL) model registry and decode. */
static pthread_mutex_t wex_wnr4_gg_mutex = PTHREAD_MUTEX_INITIALIZER;
static Wnr4GgModel wex_wnr4_gg_models[WEX_NR4_MAX_MODELS];
static unsigned char *wex_wnr4_gg_blobs[WEX_NR4_MAX_MODELS];
static size_t wex_wnr4_gg_blob_bytes[WEX_NR4_MAX_MODELS];
static int wex_wnr4_gg_model_count;
#ifdef _WIN32
static int wex_wnr4_gg_helper_ids[WEX_NR4_MAX_MODELS];
#endif

int coli_wex_register_wnr4_gg_model(const unsigned char *blob, size_t bytes, uint32_t *id) {
    Wnr4GgModel probe;
    int i, index = -1, result = 0;
    if (!blob || wnr4_gg_model_open(blob, bytes, &probe)) return -1;
    pthread_mutex_lock(&wex_wnr4_gg_mutex);
    for (i = 0; i < wex_wnr4_gg_model_count; i++)
        if (wex_wnr4_gg_models[i].id == probe.id) {
            if (wex_wnr4_gg_blob_bytes[i] != bytes || memcmp(wex_wnr4_gg_blobs[i], blob, bytes)) result = -1;
            index = i;
            break;
        }
    if (index < 0 && !result) {
        unsigned char *copy = wex_wnr4_gg_model_count < WEX_NR4_MAX_MODELS ? (unsigned char *)malloc(bytes) : NULL;
        if (!copy) result = -1;
        else {
            memcpy(copy, blob, bytes);
            index = wex_wnr4_gg_model_count;
            if (wnr4_gg_model_open(copy, bytes, &wex_wnr4_gg_models[index])) { free(copy); result = -1; }
            else {
                wex_wnr4_gg_blobs[index] = copy;
                wex_wnr4_gg_blob_bytes[index] = bytes;
#ifdef _WIN32
                pthread_once(&wex_cuda_once, wex_cuda_initialize);
                if (wex_cuda_wnr4_gg_model_fn)
                    wex_wnr4_gg_helper_ids[index] = !wex_cuda_wnr4_gg_model_fn(wex_wnr4_gg_blobs[index], wex_wnr4_gg_blob_bytes[index]);
#endif
                __atomic_store_n(&wex_wnr4_gg_model_count, index + 1, __ATOMIC_RELEASE);
            }
        }
    }
#ifdef _WIN32
    if (!result && index >= 0 && index < wex_wnr4_gg_model_count) {
        pthread_once(&wex_cuda_once, wex_cuda_initialize);
        if (wex_cuda_wnr4_gg_model_fn && !__atomic_load_n(&wex_wnr4_gg_helper_ids[index], __ATOMIC_ACQUIRE))
            __atomic_store_n(&wex_wnr4_gg_helper_ids[index], !wex_cuda_wnr4_gg_model_fn(wex_wnr4_gg_blobs[index], wex_wnr4_gg_blob_bytes[index]), __ATOMIC_RELEASE);
    }
#endif
    pthread_mutex_unlock(&wex_wnr4_gg_mutex);
    wnr4_gg_model_free(&probe);
    if (!result && id) *id = probe.id;
    return result;
}

static const Wnr4GgModel *wex_wnr4_gg_find(uint32_t id, int *in_helper) {
    int n = __atomic_load_n(&wex_wnr4_gg_model_count, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (wex_wnr4_gg_models[i].id == id) {
#ifdef _WIN32
            if (in_helper) *in_helper = __atomic_load_n(&wex_wnr4_gg_helper_ids[i], __ATOMIC_ACQUIRE);
#else
            (void)in_helper;
#endif
            return &wex_wnr4_gg_models[i];
        }
    return NULL;
}

int coli_wex_cuda_nr4_gg_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_nr4_gg != 0;
#else
    return 0;
#endif
}

int coli_wex_decode_wnr4_gg_batch_to_host(int n, uint32_t nseg, const uint32_t *types, const uint32_t *seg_bytes,
                                          const unsigned char *const *records, const size_t *totals,
                                          const uint32_t *owners, int device, unsigned char *const *dst, int *status) {
    Wnr4GgGeo geo;
    int i, failed = 0;
    if (n <= 0) return 0;
    if (!status) return n;
    for (i = 0; i < n; i++) status[i] = 1;
    if (!types || !seg_bytes || !records || !totals || !owners || !dst || wnr4_gg_geo(&geo, nseg, types, seg_bytes)) {
        for (i = 0; i < n; i++) status[i] = -1;
        return n;
    }
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (device >= 0 && wex_cuda_nr4_gg && wex_cuda_wnr4_gg_batch_host_fn) {
        wex_cuda_wnr4_gg_batch_host_fn(n, nseg, types, seg_bytes, records, totals, owners, device, dst, status);
        for (i = 0; i < n; i++)
            if (!status[i]) InterlockedIncrement64(&wex_cuda_successes);
    }
#else
    (void)device;
#endif
    for (i = 0; i < n; i++) {
        const Wnr4GgModel *model;
        unsigned char *tmp;
        uint32_t err;
        if (status[i] != 1) { failed += status[i] != 0; continue; }
        if (!records[i] || !dst[i] || totals[i] < WNR4_HEADER_BYTES) { status[i] = -1; failed++; continue; }
        model = wex_wnr4_gg_find(wex_read_u32_le(records[i] + 4u), NULL);
        if (!model) { status[i] = -1; failed++; continue; }
        tmp = (unsigned char *)malloc((size_t)geo.raw);
        if (!tmp) { status[i] = 1; failed++; continue; }
        err = wnr4_gg_decode(model, &geo, records[i], totals[i], owners[i], tmp, n == 1 ? 4 : 1);
        if (!err) {
            memcpy(dst[i], tmp, (size_t)geo.raw);
            status[i] = 0;
        } else {
            status[i] = -1;
            failed++;
        }
        free(tmp);
    }
    return failed;
}

int coli_wex_decode_wnr4_i4_batch_to_host(int n, uint32_t nmat, const uint32_t *rows, const uint32_t *cols,
                                          uint32_t pairs, const unsigned char *const *records,
                                          const size_t *totals, const uint32_t *owners, int device,
                                          unsigned char *const *dst, int *status) {
    Wnr4I4Geo geo;
    int i, failed = 0;
    if (n <= 0) return 0;
    if (!status) return n;
    for (i = 0; i < n; i++) status[i] = 1;
    if (!rows || !cols || !records || !totals || !owners || !dst || wnr4_i4_geo(&geo, nmat, rows, cols, pairs)) {
        for (i = 0; i < n; i++) status[i] = -1;
        return n;
    }
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (wex_cuda_nr4_i4 && wex_cuda_wnr4_i4_batch_host_fn) {
        wex_cuda_wnr4_i4_batch_host_fn(n, nmat, rows, cols, pairs, records, totals, owners, device, dst, status);
        for (i = 0; i < n; i++)
            if (!status[i]) InterlockedIncrement64(&wex_cuda_successes);
    }
#else
    (void)device;
#endif
    for (i = 0; i < n; i++) {
        const Wnr4I4Model *model;
        unsigned char *tmp;
        uint32_t err;
        if (status[i] != 1) { failed += status[i] != 0; continue; }
        if (!records[i] || !dst[i] || totals[i] < WNR4_HEADER_BYTES) { status[i] = -1; failed++; continue; }
        model = wex_wnr4_i4_find(wex_read_u32_le(records[i] + 4u), NULL);
        if (!model) { status[i] = -1; failed++; continue; }
        tmp = (unsigned char *)malloc((size_t)geo.raw);
        if (!tmp) { status[i] = 1; failed++; continue; }
        err = wnr4_i4_decode(model, &geo, records[i], totals[i], owners[i], tmp, n == 1 ? 4 : 1);
        if (!err) {
            memcpy(dst[i], tmp, (size_t)geo.raw);
            status[i] = 0;
        } else {
            status[i] = -1;
            failed++;
        }
        free(tmp);
    }
    return failed;
}

int coli_wex_decode_wnr4_i4_record(uint32_t nmat, const uint32_t *rows, const uint32_t *cols, uint32_t pairs,
                                   const unsigned char *record, size_t total, uint32_t owner,
                                   unsigned char *dst, size_t dst_cap) {
    Wnr4I4Geo geo;
    int st = -1;
    if (!record || !dst || !rows || !cols || wnr4_i4_geo(&geo, nmat, rows, cols, pairs) || dst_cap < geo.raw) return -1;
    coli_wex_decode_wnr4_i4_batch_to_host(1, nmat, rows, cols, pairs, &record, &total, &owner, 0, &dst, &st);
    return st;
}

int coli_wex_cuda_device_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_device_fn != NULL;
#else
    return 0;
#endif
}

int coli_wex_cuda_decode_to_device(const WexEntry *entry, const unsigned char *record, int device,
                                   unsigned char *const dst_scale[3], unsigned char *const dst_weight[3]) {
#ifdef _WIN32
    if (!entry || (entry->flags != WEX_ENTRY_NEURAL_RANS && !wex_entry_nr_model(entry) &&
                   !wex_entry_is_wnr4(entry))) return -1;
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (!wex_cuda_device_fn || (wex_entry_nr_model(entry) && !wex_cuda_model_fn) ||
        (entry->flags == WEX_ENTRY_NEURAL_RANS3 && !wex_cuda_nr3) ||
        (wex_entry_is_wnr4(entry) && !wex_cuda_nr4)) return 1;
    int status = wex_cuda_device_fn(entry, record, device, dst_scale, dst_weight);
    if (!status) InterlockedIncrement64(&wex_cuda_device_successes);
    return status;
#else
    (void)entry; (void)record; (void)device; (void)dst_scale; (void)dst_weight;
    return 1;
#endif
}

int coli_wex_cuda_batch_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_batch_fn != NULL && (wex_cuda_model_fn != NULL || wex_cuda_wnr4_model_fn != NULL);
#else
    return 0;
#endif
}

int coli_wex_cuda_decode_batch_to_device(int n, const WexEntry *const *entries,
                                         const unsigned char *const *records, int device,
                                         unsigned char *const *dst_scale, unsigned char *const *dst_weight,
                                         int *status) {
    int i, failed;
    if (n <= 0) return 0;
    if (!status) return n;
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (wex_cuda_batch_fn && (wex_cuda_model_fn || wex_cuda_wnr4_model_fn)) {
        failed = wex_cuda_batch_fn(n, entries, records, device, dst_scale, dst_weight, status);
        for (i = 0; i < n; i++)
            if (!status[i]) InterlockedIncrement64(&wex_cuda_device_successes);
        return failed;
    }
#else
    (void)entries; (void)records; (void)device; (void)dst_scale; (void)dst_weight;
#endif
    for (i = 0; i < n; i++) status[i] = 1;
    failed = n;
    return failed;
}

int coli_wex_cuda_batch_host_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_batch_host_fn != NULL && (wex_cuda_model_fn != NULL || wex_cuda_wnr4_model_fn != NULL);
#else
    return 0;
#endif
}

int coli_wex_cuda_decode_batch_to_host(int n, const WexEntry *const *entries,
                                       const unsigned char *const *records, int device,
                                       unsigned char *const *dst, int *status) {
    int i, failed;
    if (n <= 0) return 0;
    if (!status) return n;
    if (!dst) {
        for (i = 0; i < n; i++) status[i] = -1;
        return n;
    }
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (wex_cuda_batch_host_fn && (wex_cuda_model_fn || wex_cuda_wnr4_model_fn)) {
        failed = wex_cuda_batch_host_fn(n, entries, records, device, dst, status);
        for (i = 0; i < n; i++)
            if (!status[i]) InterlockedIncrement64(&wex_cuda_successes);
        return failed;
    }
#else
    (void)entries; (void)records; (void)device; (void)dst;
#endif
    for (i = 0; i < n; i++) status[i] = 1;
    failed = n;
    return failed;
}

int coli_wex_cuda_batch_host_scratch_available(void) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_batch_host_scratch_fn != NULL && (wex_cuda_model_fn != NULL || wex_cuda_wnr4_model_fn != NULL);
#else
    return 0;
#endif
}

int coli_wex_cuda_decode_batch_to_host_scratch(int n, const WexEntry *const *entries,
                                               const unsigned char *const *records, int device,
                                               unsigned char *const *dst, int *status) {
    int i, failed;
    if (n <= 0) return 0;
    if (!status) return n;
    if (!dst) {
        for (i = 0; i < n; i++) status[i] = -1;
        return n;
    }
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    if (wex_cuda_batch_host_scratch_fn && (wex_cuda_model_fn || wex_cuda_wnr4_model_fn)) {
        failed = wex_cuda_batch_host_scratch_fn(n, entries, records, device, dst, status);
        for (i = 0; i < n; i++)
            if (!status[i]) InterlockedIncrement64(&wex_cuda_successes);
        return failed;
    }
#endif
    return coli_wex_cuda_decode_batch_to_host(n, entries, records, device, dst, status);
}

int coli_wex_cuda_host_register(void *pointer, size_t bytes) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_register_fn ? wex_cuda_register_fn(pointer, bytes) : 1;
#else
    (void)pointer; (void)bytes;
    return 1;
#endif
}

int coli_wex_cuda_host_unregister(void *pointer) {
#ifdef _WIN32
    pthread_once(&wex_cuda_once, wex_cuda_initialize);
    return wex_cuda_unregister_fn ? wex_cuda_unregister_fn(pointer) : 1;
#else
    (void)pointer;
    return 1;
#endif
}

uint64_t coli_wex_cuda_device_decode_count(void) {
#ifdef _WIN32
    return (uint64_t)InterlockedCompareExchange64(&wex_cuda_device_successes, 0, 0);
#else
    return 0;
#endif
}

uint64_t coli_wex_cuda_decode_count(void) {
#ifdef _WIN32
    return (uint64_t)InterlockedCompareExchange64(&wex_cuda_successes, 0, 0);
#else
    return 0;
#endif
}

int coli_wex_container_refused(uint32_t header_flags, const char *who) {
    const char *masked = getenv("DSV4_CUDA_MOE_MASKED");
    if (!(header_flags & WEX_HEADER_CANONICAL_ZERO)) return 0;
    /* -0 weights decode as +0: proven equal on the default CUDA MoE paths, not on
     * the masked DeepGEMM path (non-deterministic, emits -0 itself) */
    if (masked && atoi(masked) != 0) {
        fprintf(stderr, "[%s] value-exact (canonical-zero) container refused: "
                        "DSV4_CUDA_MOE_MASKED is not proven value-exact\n", who);
        return 1;
    }
    fprintf(stderr, "[%s] value-exact (canonical-zero) container\n", who);
    return 0;
}

/* COLI_WEX_FAST_DECODE: unset, empty or not 0 -> the fast CPU decoder for WNR3 records; 0 -> the
 * reference. Read at each decode (a getenv next to a decode of megabytes). */
static int wex_fast_wanted(void) {
    const char *value = getenv("COLI_WEX_FAST_DECODE");
    return value && *value ? atoi(value) != 0 : 1;
}

static uint64_t wex_fast_decodes;
static int wex_cpu_reported;
/* One line, the first time a WNR3 record decodes on the CPU: which decoder. */
static void wex_cpu_report(int fast, int has_kernel) {
    if (__atomic_load_n(&wex_cpu_reported, __ATOMIC_RELAXED) || __atomic_exchange_n(&wex_cpu_reported, 1, __ATOMIC_ACQ_REL))
        return;
    if (fast)
        fprintf(stderr, "[wex] WNR3 records decode on the CPU with the fast decoder (%s; COLI_WEX_FAST_DECODE=0: the reference)\n",
                wex_fast_kernels());
    else
        fprintf(stderr, "[wex] WNR3 records decode on the CPU with the reference decoder (%s)\n",
                has_kernel ? "COLI_WEX_FAST_DECODE=0" : "the fast decoder has no kernel for this CPU");
}

const char *coli_wex_cpu_decoder(void) {
    return wexf_cpu_simd() && wex_fast_wanted() ? wex_fast_kernels() : "reference";
}
uint64_t coli_wex_fast_decode_count(void) {
    return __atomic_load_n(&wex_fast_decodes, __ATOMIC_RELAXED);
}

int coli_wex_decode_record(const WexEntry *entry, unsigned char *slab, size_t capacity) {
    const WexNr2Model *model = NULL;
    const Wnr4Model *wnr4_model = NULL;
    int in_helper = 0;
    if (wex_entry_is_wnr4(entry)) {
        size_t at = wex_record_read_offset(entry);
        if (!slab || !at || at > capacity || entry->total_bytes < WNR4_HEADER_BYTES ||
            entry->total_bytes > capacity - at) return -1;
        wnr4_model = wex_wnr4_find(wex_read_u32_le(slab + at + 4u), &in_helper);
        if (!wnr4_model) return -1;
    } else if (wex_entry_nr_model(entry)) {
        /* the record names its model at bytes 4..7 */
        size_t at = wex_record_read_offset(entry);
        if (!slab || !at || at > capacity || entry->total_bytes < WEX_NR2_HEADER_BYTES ||
            entry->total_bytes > capacity - at) return -1;
        model = wex_nr2_find(wex_read_u32_le(slab + at + 4u), &in_helper);
        if (!model) return -1;
    }
#ifdef _WIN32
    if (entry && (entry->flags == WEX_ENTRY_NEURAL_RANS ||
                  (entry->flags == WEX_ENTRY_NEURAL_RANS2 && in_helper) ||
                  (entry->flags == WEX_ENTRY_NEURAL_RANS3 && in_helper && wex_cuda_nr3) ||
                  (wex_entry_is_wnr4(entry) && in_helper && wex_cuda_nr4))) {
        pthread_once(&wex_cuda_once, wex_cuda_initialize);
        if (wex_cuda_decode_fn) {
            int status = wex_cuda_decode_fn(entry, slab, capacity);
            if (!status) {
                InterlockedIncrement64(&wex_cuda_successes);
                return 0;
            }
            if (!InterlockedExchange(&wex_cuda_failure_reported, 1))
                fprintf(stderr, "[wex] CUDA reconstruction failed/unavailable (%d); using CPU fallback.\n", status);
        }
    }
#endif
    if (wnr4_model) {
        Wnr4Geo geo;
        uint64_t raw, aligned_raw;
        size_t at = wex_record_read_offset(entry);
        unsigned char *tmp;
        uint32_t err;
        if (wex_entry_raw_sizes(entry, &raw, &aligned_raw) || aligned_raw > capacity ||
            wex_wnr4_geo_kind(entry, wnr4_model->kind, &geo)) return -1;
        tmp = (unsigned char *)calloc(1, (size_t)raw);
        if (!tmp) return -1;
        err = wnr4_decode(wnr4_model, &geo, slab + at, entry->total_bytes,
                          wex_read_u32_le(slab + at + 8u), tmp, 1);
        if (!err) memcpy(slab, tmp, (size_t)raw);
        free(tmp);
        return err ? -1 : 0;
    }
    if (model && entry->flags == WEX_ENTRY_NEURAL_RANS3) {
        /* the CPU: the fast decoder where its tables were built (the CPU has its SIMD kernel) and
         * COLI_WEX_FAST_DECODE is not 0, one thread a record (the engines decode records on several
         * threads at once); the same checks and bytes as the reference, the slab untouched on -1 */
        const WexFastModel *tables = wex_fast_models[model - wex_nr2_models];
        const int fast = tables && wex_fast_wanted();
        wex_cpu_report(fast, tables != NULL);
        if (fast) {
            static const WexFastOptions one = {1, 1, WEX_FAST_LANES, 1};
            const int status = wex_fast_decode_record(entry, slab, capacity, model, tables, &one);
            if (!status) __atomic_fetch_add(&wex_fast_decodes, UINT64_C(1), __ATOMIC_RELAXED);
            return status;
        }
    }
    if (model) return wex_decode_nr2_record(entry, slab, capacity, model);
    return wex_decode_record(entry, slab, capacity);
}
