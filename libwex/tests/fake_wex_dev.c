/* SPDX-License-Identifier: Apache-2.0
 * Copyright 2026 Ludovico Zanichelli */

/* A stand-in GPU helper for test_libwex_c (--fake-dev PATH): it exports wex_dev_get_ops with dev-ops ABI 1,
 * backend name "fake", one device and no other entry point. wex_open loads it like libwex_cuda, so the test can
 * reach the helper-found paths without a GPU: device 0 makes it the backend; an ordinal it does not have (1)
 * must leave the store on the CPU. */

#include "wex_dev_ops.h"

#ifdef _WIN32
#define FAKE_WEX_DEV_EXPORT __declspec(dllexport)
#else
#define FAKE_WEX_DEV_EXPORT __attribute__((visibility("default")))
#endif

static int fake_device_count(void) { return 1; }

static const wex_dev_ops_t fake_ops = {
    WEX_DEV_ABI_VERSION, 0u, "fake", fake_device_count,
    NULL, NULL, NULL, NULL, NULL, NULL, NULL
};

FAKE_WEX_DEV_EXPORT const wex_dev_ops_t *wex_dev_get_ops(void) { return &fake_ops; }
