# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
"""Real multi-MB WEX4 disk locality micro-benchmark (#3 Community-Clustered Physical Layout).

Exports a real WRG1 routing graph from bench_moe_graph.exe, builds a ~33.5 MiB
8-layer x 64-expert WEX4 container in scattered expert-ID order, clusters it with
wex4/wex4_cluster_layout.py (zero payload re-encoding), verifies exact SHA-256 and
canonical content digest equality via wex4.py verify, and benchmarks physical
contiguity and real OS file-read locality. Standard library only.
"""
import os
import random
import subprocess
import sys
import tempfile
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
WEX4_DIR = os.path.join(REPO, 'wex4')
BENCH_EXE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'bench_moe_graph.exe')
sys.path.insert(0, WEX4_DIR)
import wex4  # noqa: E402
import wex4_cluster_layout as cl  # noqa: E402


def _build_mxfp4_slab(rng, rows=64, scols=20):
    """3-matrix MXFP4 slab: 3 * (64*20 + 64*320) = 65,280 B -> aligns to 65,536 B (16 pages)."""
    scale_bytes = rows * scols
    weight_bytes = rows * scols * 16
    base = bytes(rng.getrandbits(8) for _ in range(4096))
    scales = (base * ((3 * scale_bytes + 4095) // 4096))[:3 * scale_bytes]
    weights = (base[::-1] * ((3 * weight_bytes + 4095) // 4096))[:3 * weight_bytes]
    return scales + weights


def _expert_tensors(layer, expert, rows=64, scols=20):
    prefix = f'layers.{layer}.experts.{expert}'
    ts = [wex4.Tensor(f'{prefix}.w{m + 1}.scale', 'F8_E8M0', (rows, scols), rows * scols) for m in range(3)]
    ts += [wex4.Tensor(f'{prefix}.w{m + 1}.weight', 'U8', (rows, scols * 16), rows * scols * 16) for m in range(3)]
    return ts


def _coalesce_spans(spans):
    """Merge immediately adjacent [offset, offset + length) spans into contiguous disk runs."""
    if not spans:
        return []
    ordered = sorted(spans, key=lambda x: x[0])
    runs = [[ordered[0][0], ordered[0][1]]]
    for off, length in ordered[1:]:
        if off == runs[-1][0] + runs[-1][1]:
            runs[-1][1] += length
        else:
            runs.append([off, length])
    return runs


def _bench_reads(path, waves_spans, coalesced=False, reps=5):
    """Measure real OS pread/seek+read throughput and latency over community waves."""
    total_bytes = 0
    total_syscalls = 0
    t0 = time.perf_counter()
    with open(path, 'rb', buffering=0) as f:
        for _ in range(reps):
            for spans in waves_spans:
                runs = _coalesce_spans(spans) if coalesced else spans
                for off, length in runs:
                    f.seek(off)
                    buf = f.read(length)
                    if len(buf) != length:
                        raise RuntimeError('short read')
                    total_bytes += length
                    total_syscalls += 1
    dt = time.perf_counter() - t0
    n_waves = len(waves_spans) * reps
    return {
        'seconds': dt,
        'us_per_wave': (dt * 1e6) / n_waves,
        'mib_per_s': (total_bytes / (1024.0 * 1024.0)) / dt,
        'syscalls_per_wave': total_syscalls / n_waves,
        'total_bytes': total_bytes,
    }


def main():
    layers, experts = 8, 64
    rng = random.Random(20261202)
    with tempfile.TemporaryDirectory() as td:
        wrg_path = os.path.join(td, 'demo_8x64.wrg1')
        raw_path = os.path.join(td, 'scattered_8x64.wex4')
        cl_path = os.path.join(td, 'clustered_8x64.wex4')
        perm_path = os.path.join(td, 'perm_8x64.json')

        # 1. Export real WRG1 graph from C99 wex_route_graph.h
        done = subprocess.run([BENCH_EXE, '--export-wrg1', wrg_path, str(layers), str(experts)],
                              capture_output=True, text=True, check=True)
        wrg_info = cl.load_wrg1(wrg_path)

        # 2. Build ~33.5 MiB scattered WEX4 container (512 EXPERT records x 64 KiB)
        recs = []
        for L in range(layers):
            for e in range(experts):
                slab = _build_mxfp4_slab(rng)
                recs.append(wex4.Record(
                    _expert_tensors(L, e), len(slab), lambda d=slab: d,
                    flags=wex4.REC_EXPERT, owner=(L << 16) | e
                ))
        wex4.write(raw_path, recs, meta=b'{"bench":"disk-locality-8x64"}',
                   layers=layers, experts=experts)
        file_mib = os.path.getsize(raw_path) / (1024.0 * 1024.0)

        # 3. Physically cluster records using WRG1 graph (zero payload re-encoding!)
        t_cl0 = time.perf_counter()
        summary = cl.cluster_layout(raw_path, cl_path, wrg_path, perm_out=perm_path)
        t_cl_ms = (time.perf_counter() - t_cl0) * 1e3

        # 4. Verify BOTH containers with unmodified wex4.py verify + canonical digest equality
        for label, p in (('scattered', raw_path), ('clustered', cl_path)):
            v = subprocess.run([sys.executable, '-I', os.path.join(WEX4_DIR, 'wex4.py'), 'verify', p],
                               capture_output=True, text=True)
            if v.returncode != 0:
                raise RuntimeError(f'wex4.py verify failed on {label}: {v.stdout} {v.stderr}')

        with open(raw_path, 'rb') as f0, open(cl_path, 'rb') as f1:
            rd0, rd1 = wex4.Reader(f0), wex4.Reader(f1)
            d0 = cl.canonical_content_digest(rd0, verify=True)
            d1 = cl.canonical_content_digest(rd1, verify=True)
            assert d0 == d1, 'canonical content digest mismatch'
            assert {r[9] for r in rd0.records} == {r[9] for r in rd1.records}, 'record SHA set mismatch'

            # Build per-(layer, community) read waves (top-8 hottest experts per community in each layer)
            comms = wrg_info['communities']
            gods = wrg_info['god_scores']
            ep = {int(k): {int(oe): int(ne) for oe, ne in v.items()}
                  for k, v in summary['expert_perm'].items()}

            scat_waves, clus_waves = [], []
            for L in range(layers):
                by_c = {}
                for e in range(experts):
                    by_c.setdefault(comms[L][e], []).append(e)
                for cid, eids in sorted(by_c.items()):
                    if len(eids) < 4:
                        continue
                    # Pick top-8 hottest co-community experts (ranked by god_score descending)
                    eids_hot = sorted(eids, key=lambda e: (-gods[L][e], e))
                    pick = eids_hot[:8]
                    s_spans = [(rd0.records[L * experts + e][0], rd0.records[L * experts + e][1]) for e in pick]
                    c_spans = [(rd1.records[L * experts + ep[L][e]][0],
                                rd1.records[L * experts + ep[L][e]][1]) for e in pick]
                    scat_waves.append(s_spans)
                    clus_waves.append(c_spans)

        # Warmup + measure real unbuffered OS file reads
        _bench_reads(raw_path, scat_waves, coalesced=False, reps=1)
        _bench_reads(cl_path, clus_waves, coalesced=True, reps=1)

        m_scat = _bench_reads(raw_path, scat_waves, coalesced=False, reps=12)
        m_clus_indiv = _bench_reads(cl_path, clus_waves, coalesced=False, reps=12)
        m_clus_coal = _bench_reads(cl_path, clus_waves, coalesced=True, reps=12)

        b, a = summary['before_stats'], summary['after_stats']
        print('\n====================================================================')
        print(f'BENCHMARK #3: WEX4 Community-Clustered Physical Disk Layout ({layers}L x {experts}E, {file_mib:.2f} MiB)')
        print('====================================================================')
        print(f'WRG1 graph          : {wrg_info["layers"]}x{wrg_info["experts"]}, {wrg_info["num_comms"]} communities '
              f'(generated by bench_moe_graph.exe)')
        print(f'Repack time         : {t_cl_ms:.1f} ms  | moved {summary["moved_records"]}/{summary["records"]} records  '
              f'| re-encoded: {summary["reencoded_records"]} (ZERO payload re-encoding)')
        print(f'Verification        : wex4.py verify PASS on both containers; record SHA-256 multiset IDENTICAL')
        print(f'Canonical digest    : {d0.hex()} (100% IDENTICAL)')
        print(f'Root hash           : {summary["old_root"][:16]}... -> {summary["new_root"][:16]}...')
        print('\nPhysical contiguity (all co-community groups per layer):')
        print(f'  Scattered layout  : runs={b["runs"]} (optimal={b["groups"]}) | seeks={b["seeks"]} '
              f'| mean gap={b["mean_gap_bytes"]:,.0f} B | wasted span={b["total_wasted_span_bytes"]:,} B')
        print(f'  Clustered layout  : runs={a["runs"]} (optimal={a["groups"]}) | seeks={a["seeks"]} '
              f'| mean gap={a["mean_gap_bytes"]:,.0f} B | wasted span={a["total_wasted_span_bytes"]:,} B')
        print(f'\nReal OS unbuffered read benchmark ({len(scat_waves)} community waves x 12 reps, 64 KiB/expert):')
        print(f'  Scattered (individual reads) : {m_scat["us_per_wave"]:7.1f} us/wave | {m_scat["mib_per_s"]:7.1f} MiB/s '
              f'| {m_scat["syscalls_per_wave"]:.2f} reads/wave')
        print(f'  Clustered (individual reads) : {m_clus_indiv["us_per_wave"]:7.1f} us/wave | {m_clus_indiv["mib_per_s"]:7.1f} MiB/s '
              f'| {m_clus_indiv["syscalls_per_wave"]:.2f} reads/wave '
              f'({m_scat["us_per_wave"] / m_clus_indiv["us_per_wave"]:.2f}x)')
        print(f'  Clustered (coalesced burst)  : {m_clus_coal["us_per_wave"]:7.1f} us/wave | {m_clus_coal["mib_per_s"]:7.1f} MiB/s '
              f'| {m_clus_coal["syscalls_per_wave"]:.2f} reads/wave '
              f'({m_scat["us_per_wave"] / m_clus_coal["us_per_wave"]:.2f}x)')
        if done.stderr:
            print(done.stderr.strip())


if __name__ == '__main__':
    main()
