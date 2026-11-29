# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
"""Same-drive A/B NVMe latency probe: safetensors (6 tensor reads / 2 coalesced reads) vs WEX4 (1 read).

Read-only. Uses FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED on Windows so the OS page cache is bypassed
identically for every arm. Refuses to run while KAIRA or a Colibri engine process is running.
"""
import argparse
import ctypes
import json
import os
import random
import struct
import subprocess
import sys
import threading
import time
from ctypes import wintypes

PAGE = 4096
ENGINE_PREFIXES = ("kaira", "deepseek_v4", "qwen3", "colibri")
k32 = ctypes.WinDLL("kernel32", use_last_error=True)


class OVERLAPPED(ctypes.Structure):
    _fields_ = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", wintypes.DWORD),
        ("OffsetHigh", wintypes.DWORD),
        ("hEvent", wintypes.HANDLE),
    ]


def _bind():
    sig = {
        "CreateFileW": (wintypes.HANDLE, [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID,
                                          wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]),
        "ReadFile": (wintypes.BOOL, [wintypes.HANDLE, wintypes.LPVOID, wintypes.DWORD,
                                     ctypes.POINTER(wintypes.DWORD), ctypes.POINTER(OVERLAPPED)]),
        "GetOverlappedResult": (wintypes.BOOL, [wintypes.HANDLE, ctypes.POINTER(OVERLAPPED),
                                                ctypes.POINTER(wintypes.DWORD), wintypes.BOOL]),
        "CreateEventW": (wintypes.HANDLE, [wintypes.LPVOID, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR]),
        "ResetEvent": (wintypes.BOOL, [wintypes.HANDLE]),
        "CloseHandle": (wintypes.BOOL, [wintypes.HANDLE]),
        "VirtualAlloc": (wintypes.LPVOID, [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]),
        "VirtualFree": (wintypes.BOOL, [wintypes.LPVOID, ctypes.c_size_t, wintypes.DWORD]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(k32, name)
        fn.restype, fn.argtypes = res, args


_bind()
INVALID = ctypes.c_void_p(-1).value
ERROR_IO_PENDING = 997


def check_no_engine():
    out = subprocess.run(["tasklist", "/fo", "csv", "/nh"], capture_output=True, text=True, check=True).stdout
    imgs = [line.split('","')[0].strip('"') for line in out.splitlines() if line.startswith('"')]
    found = sorted({i for i in imgs if i.lower().startswith(ENGINE_PREFIXES)})
    if found:
        raise RuntimeError(f"Refusing to run while engine/host is active: {', '.join(found)}")


def open_unbuffered(path):
    h = k32.CreateFileW(path, 0x80000000, 1, None, 3, 0x20000000 | 0x40000000, None)
    if not h or h == INVALID:
        raise OSError(ctypes.get_last_error(), f"CreateFileW failed: {path}")
    return h


def align_span(off, length):
    a0 = (off // PAGE) * PAGE
    a1 = ((off + length + PAGE - 1) // PAGE) * PAGE
    return a0, a1 - a0


def read_one(h, buf, ov, ev, off, nbytes, min_bytes):
    k32.ResetEvent(ev)
    ov.Offset = off & 0xFFFFFFFF
    ov.OffsetHigh = (off >> 32) & 0xFFFFFFFF
    ov.hEvent = ev
    got = wintypes.DWORD(0)
    ok = k32.ReadFile(h, buf, nbytes, ctypes.byref(got), ctypes.byref(ov))
    if not ok:
        err = ctypes.get_last_error()
        if err != ERROR_IO_PENDING:
            raise OSError(err, f"ReadFile failed at off={off} len={nbytes}")
        if not k32.GetOverlappedResult(h, ctypes.byref(ov), ctypes.byref(got), True):
            raise OSError(ctypes.get_last_error(), f"GetOverlappedResult failed at off={off}")
    if got.value < min_bytes:
        raise IOError(f"short read {got.value} < {min_bytes}")
    return got.value


def load_v41_plan(st_dir, wex_path, n_experts, seed):
    with open(os.path.join(st_dir, "model.safetensors.index.json"), "r", encoding="utf-8") as f:
        wm = json.load(f)["weight_map"]
    # Parse WEX4 record table (72 B per record: Q Q Q B B H I I I I I 32s -> wait: 8+8+8+1+1+2+4+4+4+4+4+32 = 80? No!
    # WEX4-SPEC 5.2: offset(Q) stored(Q) decoded(Q) codec(B) flags(B) blob(H) owner(I) first_t(I) t_cnt(I) sha256(32s) = 72 B)
    with open(wex_path, "rb") as f:
        hp = f.read(4096)
        magic, vmaj, vmin, req, opt, fbytes, idx_off, idx_bytes, nblob, nrec, nten, nlay, nexp, maxdec = (
            struct.unpack_from("<IHHQQQQQIIIIII", hp, 0)
        )
        assert magic == 0x57455834, f"bad magic {hex(magic)}"
        f.seek(idx_off + nblob * 64)
        wex_recs = []
        for _ in range(nrec):
            off, stored, decoded, codec, flags, blob, owner, first_t, t_cnt, _sha = struct.unpack("<QIIHHIIII32s4x", f.read(72))
            wex_recs.append((off, stored, decoded))

    # Build list of routed layers present in safetensors
    layers = sorted({int(k.split(".")[1]) for k in wm if ".ffn.experts.0.w1.weight" in k})
    assert len(layers) == nlay, f"layers {len(layers)} != {nlay}"
    rng = random.Random(seed)
    chosen = [(rng.randrange(nlay), rng.randrange(nexp)) for _ in range(n_experts)]

    hdr_cache = {}
    def get_hdr(sh):
        if sh not in hdr_cache:
            with open(os.path.join(st_dir, sh), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr_cache[sh] = (8 + n, json.loads(f.read(n)))
        return hdr_cache[sh]

    needed_shards = set()
    st6_ops, st2_ops, wex_wnr4_ops, wex_raw_ops = [], [], [], []
    for li, ei in chosen:
        L = layers[li]
        raw_spans = []
        for w in ("w1", "w2", "w3"):
            for s in ("scale", "weight"):
                k = f"layers.{L}.ffn.experts.{ei}.{w}.{s}"
                sh = wm[k]
                needed_shards.add(sh)
                base, h = get_hdr(sh)
                o0, o1 = h[k]["data_offsets"]
                raw_spans.append((sh, base + o0, o1 - o0))
        raw_spans.sort()
        st6_ops.append([(sh, *align_span(o, l), l) for sh, o, l in raw_spans])

        # Coalesce contiguous tensors in the same shard
        merged = []
        for sh, o, l in raw_spans:
            if merged and merged[-1][0] == sh and merged[-1][1] + merged[-1][2] == o:
                merged[-1] = (sh, merged[-1][1], merged[-1][2] + l)
            else:
                merged.append((sh, o, l))
        st2_ops.append([(sh, *align_span(o, l), l) for sh, o, l in merged])

        rec_idx = li * nexp + ei
        off, stored, decoded = wex_recs[rec_idx]
        wex_wnr4_ops.append([("__WEX__", off, stored, stored)])
        # RAW-sized single aligned read (18,800,640 B = exact decoded expert slab) at the same file region
        raw_off = min(off, fbytes - decoded)
        raw_off = (raw_off // PAGE) * PAGE
        wex_raw_ops.append([("__WEX__", raw_off, decoded, decoded)])

    return needed_shards, st6_ops, st2_ops, wex_wnr4_ops, wex_raw_ops


def run_arm(handles, ops, qd):
    n = len(ops)
    idx_lock = threading.Lock()
    next_idx = [0]
    lats = [0.0] * n
    bytes_read = [0] * n
    reads_done = [0] * n
    errors = []

    max_chunk = max(l for ex in ops for _, _, l, _ in ex)
    buf_size = ((max_chunk + PAGE - 1) // PAGE) * PAGE

    def worker():
        buf = k32.VirtualAlloc(None, buf_size, 0x3000, 0x04)
        ev = k32.CreateEventW(None, True, False, None)
        ov = OVERLAPPED()
        try:
            while True:
                with idx_lock:
                    i = next_idx[0]
                    if i >= n:
                        break
                    next_idx[0] = i + 1
                ex = ops[i]
                t0 = time.perf_counter()
                b = 0
                for sh, off, length, min_b in ex:
                    b += read_one(handles[sh], buf, ov, ev, off, length, min_b)
                t1 = time.perf_counter()
                lats[i] = (t1 - t0) * 1000.0
                bytes_read[i] = b
                reads_done[i] = len(ex)
        except Exception as e:
            errors.append(e)
        finally:
            k32.CloseHandle(ev)
            k32.VirtualFree(buf, 0, 0x8000)

    t_start = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(qd)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t_start
    if errors:
        raise errors[0]

    s_lats = sorted(lats)
    p50 = s_lats[int(0.50 * (n - 1))]
    p95 = s_lats[int(0.95 * (n - 1))]
    p99 = s_lats[int(0.99 * (n - 1))]
    mean = sum(lats) / n
    tot_b = sum(bytes_read)
    decoded_b = n * 18_800_640
    return {
        "qd": qd,
        "experts": n,
        "reads_per_expert": sum(reads_done) / n,
        "disk_bytes": tot_b,
        "decoded_bytes": decoded_b,
        "wall_s": wall,
        "disk_gbs": tot_b / wall / 1e9,
        "eff_gbs": decoded_b / wall / 1e9,
        "p50_ms": p50,
        "p95_ms": p95,
        "p99_ms": p99,
        "mean_ms": mean,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--st-dir", required=True)
    ap.add_argument("--wex", required=True)
    ap.add_argument("--experts", type=int, default=160)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--qds", default="1,2,4,8,16")
    ap.add_argument("--json", required=True)
    args = ap.parse_args()

    check_no_engine()
    shards, st6, st2, wnr4, wraw = load_v41_plan(args.st_dir, args.wex, args.experts, args.seed)
    handles = {"__WEX__": open_unbuffered(args.wex)}
    for sh in sorted(shards):
        handles[sh] = open_unbuffered(os.path.join(args.st_dir, sh))

    qds = [int(x) for x in args.qds.split(",")]
    arms = [
        ("safetensors_6r", st6),
        ("safetensors_2r", st2),
        ("wex4_raw_1r", wraw),
        ("wex4_wnr4_1r", wnr4),
    ]
    results = []
    print(f"{'arm':<16} {'QD':>3} {'r/ex':>4} {'disk GB/s':>9} {'eff GB/s':>9} {'p50 ms':>8} {'p95 ms':>8} {'p99 ms':>8} {'mean ms':>8}")
    try:
        for qd in qds:
            for name, ops in arms:
                r = run_arm(handles, ops, qd)
                r["arm"] = name
                results.append(r)
                print(
                    f"{name:<16} {qd:>3} {r['reads_per_expert']:>4.1f} {r['disk_gbs']:>9.2f} {r['eff_gbs']:>9.2f} "
                    f"{r['p50_ms']:>8.2f} {r['p95_ms']:>8.2f} {r['p99_ms']:>8.2f} {r['mean_ms']:>8.2f}",
                    flush=True,
                )
    finally:
        for h in handles.values():
            k32.CloseHandle(h)

    with open(args.json, "w", encoding="utf-8") as f:
        json.dump({"experts": args.experts, "seed": args.seed, "decoded_bytes_per_expert": 18_800_640, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
