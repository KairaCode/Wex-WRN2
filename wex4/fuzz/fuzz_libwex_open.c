/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */
/* Fuzzing harness for the libwex SDK (libwex/include/wex_store.h): the input is a whole WEX4 file.
 *
 * The input is written to a temporary file (wex_open takes a path) and opened twice, CPU only (gpu_device -2 and
 * gpu_helper_path "0": no GPU helper is looked for), with buffered reads, no L2 cache and one CPU thread:
 *
 *  1. as it is, with the first-read SHA-256 of every record checked (WEX_VERIFY_ON): the path of a damaged or
 *     tampered file, where a mutated byte is stopped by the first hash that covers it.
 *  2. cut to a multiple of 4096 bytes, with file_bytes set to that size and the index and header hashes
 *     recomputed (as fuzz_wex4_file does), the record hashes not checked (WEX_VERIFY_OFF): the path of a hostile
 *     writer, where the mutation reaches the header and index validators of wex_open and the record decoders
 *     (RAW, WBP1, WNR3 and the four WNR4 kinds of codec 8).
 *
 * When the store opens, every record is fetched by its flat index (WEX_FETCH_BY_RECORD_ID) into a buffer of the
 * decoded size that wex_record_layout gives, then the store is closed. Besides what the sanitizers catch, two
 * properties must hold: no record is larger than the max_record_decoded_bytes of wex_info, and a record that was
 * fetched once is fetched again, with WEX_FETCH_SCRATCH, to the same bytes.
 *
 * A header may claim up to 2^30 decoded bytes for one record; a file that claims more than FUZZ_MAX_DECODED is
 * opened but not fetched. That is a limit of this harness, not of the format. There is no custom mutator:
 * the WNR4 records are reached only through the seeds (the valid codec-8 files of wex4/vectors) and libFuzzer's
 * own mutations. Under MemorySanitizer (scripts/sanitize_c.sh msan) the harness does nothing: on Linux libwex reads
 * through io_uring when the kernel offers it, and MemorySanitizer does not see the kernel's writes into those
 * buffers. Not observed: under WSL2 libwex fell back to pread, and a copy of this harness built without the skip
 * ran clean under MemorySanitizer on its seeds; the committed harness checks nothing under MemorySanitizer. */
#include "wex_store.h"
#include "wex4.h"
#include "fuzz_common.h"

#define FUZZ_MAX_DECODED (64u << 20)

#if defined(__has_feature)
#if __has_feature(memory_sanitizer)
#define FUZZ_SKIP_ALL 1
#endif
#endif

static char temp_path[1024];
static unsigned long long count_inputs, count_opened[2], count_fetched[2];

static void fuzz_report(void) {
    fprintf(stderr, "fuzz_libwex_open: %llu inputs, opened %llu as they are and %llu with the header and index hashes "
            "recomputed, %llu and %llu records fetched, %llu different records\n", count_inputs, count_opened[0],
            count_opened[1], count_fetched[0], count_fetched[1], fuzz_distinct);
}

static void fuzz_cleanup(void) {
    if (temp_path[0]) remove(temp_path);
}

/* file_bytes set to len and the index and header hashes recomputed, as in fuzz_wex4_file */
static void reseal(unsigned char *file, uint64_t len) {
    uint64_t at = wex4_u64(file + 32u), bytes = wex4_u64(file + 40u);
    unsigned int i;
    for (i = 0; i < 8u; i++) file[24u + i] = (unsigned char)(len >> (i * 8u));
    if (at <= len && bytes <= len - at) wex4_sha256(file + at, (size_t)bytes, file + 96u);
    wex4_sha256(file, WEX4_HEADER_HASHED, file + WEX4_HEADER_HASHED);
}

static void open_and_fetch(const unsigned char *file, size_t size, int pass) {
    wex_open_opts_t opts;
    wex_info_t info;
    wex_store_t *s;
    char err[256];
    uint32_t r;

    fuzz_write_file(temp_path, file, size);
    wex_open_opts_init(&opts);
    opts.verify = pass ? WEX_VERIFY_OFF : WEX_VERIFY_ON;
    opts.io_direct = 0;
    opts.cpu_threads = 1;
    opts.gpu_device = -2;
    opts.gpu_helper_path = "0";
    s = wex_open(temp_path, &opts, err, sizeof err);
    if (!s) return;
    count_opened[pass]++;
    FUZZ_REQUIRE(wex_info(s, &info) == WEX_OK, "wex_info fails on a store that opened");
    if (info.max_record_decoded_bytes <= FUZZ_MAX_DECODED) {
        for (r = 0; r < info.num_records; r++) {
            int id = (int)r, st = 0;
            wex_layout_t lay;
            unsigned char *a, *b;
            void *dst[1];
            size_t cap[1];
            if (wex_record_layout(s, 0, id, WEX_FETCH_BY_RECORD_ID, &lay) != WEX_OK) continue;
            FUZZ_REQUIRE(lay.decoded_bytes <= info.max_record_decoded_bytes,
                         "a record is larger than max_record_decoded_bytes");
            a = (unsigned char *)malloc(lay.decoded_bytes ? (size_t)lay.decoded_bytes : 1u);
            b = (unsigned char *)malloc(lay.decoded_bytes ? (size_t)lay.decoded_bytes : 1u);
            if (!a || !b) abort();
            dst[0] = a;
            cap[0] = (size_t)lay.decoded_bytes;
            if (!wex_fetch_host(s, 0, &id, 1, dst, cap, WEX_FETCH_BY_RECORD_ID, &st) && st == WEX_OK) {
                count_fetched[pass]++;
                fuzz_note_distinct(a, cap[0]);
                dst[0] = b;
                FUZZ_REQUIRE(!wex_fetch_host(s, 0, &id, 1, dst, cap, WEX_FETCH_BY_RECORD_ID | WEX_FETCH_SCRATCH, &st)
                             && st == WEX_OK && !memcmp(a, b, cap[0]),
                             "a record fetched twice gives two results");
            }
            free(a);
            free(b);
        }
    }
    wex_close(s);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    size_t len = size & ~(size_t)(WEX4_PAGE - 1u);
    unsigned char *file;
#ifdef FUZZ_SKIP_ALL
    (void)data;
    (void)len;
    return 0;
#endif
    if (!count_inputs++) {
        fuzz_temp_path(temp_path, sizeof temp_path, "libwex.wex4");
        atexit(fuzz_cleanup);
        atexit(fuzz_report);
    }
    if (size < WEX4_PAGE) return 0;

    open_and_fetch(data, size, 0);

    file = fuzz_exact_copy(data, len);
    reseal(file, len);
    open_and_fetch(file, len, 1);
    free(file);
    return 0;
}
