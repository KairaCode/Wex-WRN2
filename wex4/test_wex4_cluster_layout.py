# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
"""Tests for wex4/wex4_cluster_layout.py: RAW, WBP1, WNR4 round-trips, WRG1 graph parsing,
physical contiguity improvement, permutation refusals, and CLI exit codes. Standard library only.

    python -I wex4/test_wex4_cluster_layout.py
"""
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import wex4  # noqa: E402
import wex4_cluster_layout as cl  # noqa: E402


def _fp4_slab(rng, shapes, noise=False):
    """Build a synthetic MXFP4 (kind 0) 3-matrix expert slab."""
    scales, weights = [], []
    for rows, scols in shapes:
        sc = rows * scols
        if noise:
            scales.append(bytes(rng.getrandbits(8) for _ in range(sc)))
            weights.append(bytes(rng.getrandbits(8) for _ in range(sc * 16)))
            continue
        scales.append(bytes(120 + rng.randrange(-1, 2) for _ in range(sc)))
        w = bytearray(sc * 16)
        for blk in range(sc):
            for j in range(32):
                r = rng.randrange(100)
                a = 0 if r < 45 else 1 if r < 72 else 2 if r < 86 else 3 if r < 94 else 4 if r < 98 else 7
                nib = a | (8 if rng.getrandbits(1) else 0)
                idx = blk * 32 + j
                if idx & 1:
                    w[idx >> 1] |= nib << 4
                else:
                    w[idx >> 1] = nib
        weights.append(bytes(w))
    return b''.join(scales) + b''.join(weights)


def _expert_tensors(layer, expert, shapes):
    prefix = f'layers.{layer}.experts.{expert}'
    ts = [wex4.Tensor(f'{prefix}.w{m + 1}.scale', 'F8_E8M0', (r, c), r * c)
          for m, (r, c) in enumerate(shapes)]
    ts += [wex4.Tensor(f'{prefix}.w{m + 1}.weight', 'U8', (r, c * 16), r * c * 16)
           for m, (r, c) in enumerate(shapes)]
    return ts


def _skewed(rng, n):
    weights = [int(10000 * 0.8 ** abs(i - 120)) + (i % 7 == 0) for i in range(256)]
    return bytes(rng.choices(range(256), weights, k=n))


def _bf16(rng, n, sigma=0.05):
    return b''.join(struct.pack('<f', rng.gauss(0, sigma))[2:] for _ in range(n))


def _make_wrg1(layers, experts, comm_grid, god_grid=None, num_comms=4, active_comm=0):
    """Build a valid checksummed WRG1 binary graph matching wex_route_graph.h."""
    max_hops, t_slots, c_slots = 3, 8, 8
    n = layers * experts
    body_bytes = n * (13 + max_hops * 2 + max_hops * t_slots * 4 + c_slots * 4)
    buf = bytearray()
    buf += cl.WRG1_HEADER.pack(
        cl.WRG1_MAGIC, 1, 0, layers, experts, max_hops, t_slots, c_slots,
        num_comms, active_comm, body_bytes
    )
    flat_c = [comm_grid[L][e] for L in range(layers) for e in range(experts)]
    flat_g = ([god_grid[L][e] for L in range(layers) for e in range(experts)]
              if god_grid is not None else [10] * n)
    buf += struct.pack(f'<{n}H', *flat_c)
    buf += struct.pack(f'<{n}I', *flat_g)
    buf += struct.pack(f'<{n}I', *([1] * n))      # node_hits
    buf += struct.pack(f'<{n}H', *([0] * n))      # bridge_q8
    buf += bytes(n)                                # pinned
    buf += bytes(n * max_hops * 2)                 # trans_obs
    empty_edge = struct.pack('<HH', 0xFFFF, 0)
    buf += empty_edge * (n * max_hops * t_slots)   # trans
    buf += empty_edge * (n * c_slots)              # coact
    assert len(buf) == 32 + body_bytes
    crc = cl._fnv1a_32(buf)
    buf += struct.pack('<I', crc)
    return bytes(buf)


def _run_wex4_verify(path, dll=None):
    cmd = [sys.executable, '-I', os.path.join(HERE, 'wex4.py'), 'verify', path]
    if dll:
        cmd += ['--dll', dll]
    done = subprocess.run(cmd, capture_output=True, text=True)
    digest = None
    for line in done.stdout.splitlines():
        if 'content digest ' in line:
            digest = line.split('content digest ')[1].split()[0]
    return done.returncode, digest, done.stdout, done.stderr


def _run_cli(*args):
    cmd = [sys.executable, '-I', os.path.join(HERE, 'wex4_cluster_layout.py'), *args]
    return subprocess.run(cmd, capture_output=True, text=True)


def _find_dll(name):
    candidates = [
        os.path.join(HERE, 'out', name),
        os.path.join(HERE, '..', 'out', 'wnr4mx-test', name),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return None


class TestClusterLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name

    def tearDown(self):
        self.tmp.cleanup()

    def _p(self, name):
        return os.path.join(self.d, name)

    def _build_raw_expert_container(self, path, layers=2, experts=12, seed=20261202, shapes=None):
        rng = random.Random(seed)
        shapes = shapes or [(32, 4), (32, 4), (32, 4)]
        recs = []
        norm0 = bytes(rng.getrandbits(8) for _ in range(4096))
        recs.append(wex4.Record([wex4.Tensor('embed.norm', 'F32', (1024,), 4096)], 4096, lambda d=norm0: d))
        for L in range(layers):
            for e in range(experts):
                slab = _fp4_slab(rng, shapes, noise=(e == experts - 1))
                recs.append(wex4.Record(
                    _expert_tensors(L, e, shapes), len(slab), lambda d=slab: d,
                    flags=wex4.REC_EXPERT, owner=(L << 16) | e
                ))
        head = bytes(rng.getrandbits(8) for _ in range(4096))
        recs.append(wex4.Record([wex4.Tensor('lm_head.bias', 'F32', (1024,), 4096)], 4096, lambda d=head: d))
        empty = [wex4.Tensor('zero.empty', 'F32', (0, 4), 0)]
        meta = b'{"model":"synthetic-moe","note":"preserve-exact"}'
        wex4.write(path, recs, empty=empty, meta=meta, layers=layers, experts=experts,
                   required=0, optional=wex4.OPT_ST_SOURCES)

    def test_raw_expert_roundtrip_and_contiguity(self):
        src = self._p('raw_orig.wex4')
        out = self._p('raw_clustered.wex4')
        back = self._p('raw_restored.wex4')
        cmap_path = self._p('comm.json')
        perm_path = self._p('perm.json')
        inv_path = self._p('inv.json')

        self._build_raw_expert_container(src, layers=2, experts=12)
        # Interleaved communities (0,1,2,3,0,1,2,3,...) = worst-case scattered layout
        comms = [[e % 4 for e in range(12)] for _ in range(2)]
        with open(cmap_path, 'w', encoding='utf-8') as f:
            json.dump({'layers': 2, 'experts': 12, 'communities': comms}, f)

        rc0, d_orig, _, _ = _run_wex4_verify(src)
        self.assertEqual(rc0, 0)

        res = cl.cluster_layout(src, out, cmap_path, perm_out=perm_path)
        self.assertEqual(res['reencoded_records'], 0, 'RAW clustering must do zero re-encoding')
        self.assertGreater(res['moved_records'], 0)
        self.assertNotEqual(res['old_root'], res['new_root'])

        # Contiguity improvement: scattered -> 1 contiguous run per (layer, comm), 0-byte gaps
        b, a = res['before_stats'], res['after_stats']
        self.assertEqual(b['groups'], 8)
        self.assertGreater(b['runs'], b['groups'])
        self.assertGreater(b['mean_gap_bytes'], 0.0)
        self.assertGreater(b['total_wasted_span_bytes'], 0)
        self.assertEqual(a['runs'], a['groups'])
        self.assertEqual(a['seeks'], 0)
        self.assertEqual(a['mean_gap_bytes'], 0.0)
        self.assertEqual(a['total_wasted_span_bytes'], 0)

        # wex4.py verify passes on clustered output
        rc1, _, _, err1 = _run_wex4_verify(out)
        self.assertEqual(rc1, 0, err1)

        # Preserve metadata, flags, optional_features, every tensor bit-identical, every record SHA verbatim
        with open(src, 'rb') as f0, open(out, 'rb') as f1:
            rd0, rd1 = wex4.Reader(f0), wex4.Reader(f1)
            self.assertEqual(rd0.meta, rd1.meta)
            self.assertEqual(rd0.required, rd1.required)
            self.assertEqual(rd0.optional, rd1.optional)
            self.assertEqual(rd0.layers, rd1.layers)
            self.assertEqual(rd0.experts, rd1.experts)
            self.assertEqual(cl.canonical_content_digest(rd0), cl.canonical_content_digest(rd1))
            self.assertEqual({r[9] for r in rd0.records}, {r[9] for r in rd1.records})
            for name in rd0.by_name:
                self.assertEqual(rd0.tensor(name), rd1.tensor(name))

        # Inverse permutation restores EXACT table-order wex4.py verify content_digest AND exact root
        with open(perm_path, 'r', encoding='utf-8') as f:
            pinfo = json.load(f)
        with open(inv_path, 'w', encoding='utf-8') as f:
            json.dump({'record_order': pinfo['record_inv_perm']}, f)
        res_back = cl.cluster_layout(out, back, inv_path)
        self.assertEqual(res_back['reencoded_records'], 0)
        self.assertEqual(res_back['new_root'], res['old_root'])
        rc2, d_back, _, _ = _run_wex4_verify(back)
        self.assertEqual(rc2, 0)
        self.assertEqual(d_back, d_orig)

    def test_wbp1_and_split_tensor_roundtrip(self):
        rng = random.Random(20261203)
        src = self._p('wbp1_orig.wex4')
        out = self._p('wbp1_clustered.wex4')
        back = self._p('wbp1_restored.wex4')
        cmap_path = self._p('wbp1_comm.json')
        perm_path = self._p('wbp1_perm.json')
        inv_path = self._p('wbp1_inv.json')

        T = wex4.Tensor
        s0, s1, s2, s3 = _skewed(rng, 20000), _bf16(rng, 10000), _skewed(rng, 20000), _bf16(rng, 10000)
        big = _bf16(rng, 24000)
        parts = [big[:18000], big[18000:36000], big[36000:]]
        noise = bytes(rng.getrandbits(8) for _ in range(9000))
        recs = [
            wex4.Record([T('r0.skew', 'F8_E4M3', (20000,), 20000)], 20000, lambda d=s0: d, ('bp', 1, 0)),
            wex4.Record([T('r1.bf16', 'BF16', (10000,), 20000)], 20000, lambda d=s1: d, ('bp', 2, 1)),
            wex4.Record([T('r2.big', 'BF16', (24000,), 48000)], 18000, lambda d=parts[0]: d, ('bp', 2, 1), parts=3),
            wex4.Record([], 18000, lambda d=parts[1]: d, ('bp', 2, 1)),
            wex4.Record([], 12000, lambda d=parts[2]: d, ('bp', 2, 0)),
            wex4.Record([T('r5.noise', 'U8', (9000,), 9000)], 9000, lambda d=noise: d, ('bp', 1, 0)),
            wex4.Record([T('r6.skew', 'F8_E4M3', (20000,), 20000)], 20000, lambda d=s2: d, ('bp', 1, 0)),
            wex4.Record([T('r7.bf16', 'BF16', (10000,), 20000)], 20000, lambda d=s3: d, ('bp', 2, 1)),
        ]
        empty = [T('empty.z', 'U8', (0,), 0)]
        wex4.write(src, recs, empty=empty, meta=b'{"codec":"wbp1"}', chunk_log2=10)

        # Assign interleaved communities: comm 1 = {0, 6}, comm 0 = {1, 2..4, 7}, comm 2 = {5}
        rc_map = {'0': 1, '1': 0, '2': 0, '3': 0, '4': 0, '5': 2, '6': 1, '7': 0}
        with open(cmap_path, 'w', encoding='utf-8') as f:
            json.dump({'record_communities': rc_map}, f)

        rc0, d_orig, _, _ = _run_wex4_verify(src)
        self.assertEqual(rc0, 0)

        res = cl.cluster_layout(src, out, cmap_path, perm_out=perm_path)
        self.assertGreater(res['moved_records'], 0)
        self.assertLess(res['after_stats']['runs'], res['before_stats']['runs'])
        self.assertEqual(res['after_stats']['mean_gap_bytes'], 0.0)

        rc1, _, _, err1 = _run_wex4_verify(out)
        self.assertEqual(rc1, 0, err1)

        with open(src, 'rb') as f0, open(out, 'rb') as f1:
            rd0, rd1 = wex4.Reader(f0), wex4.Reader(f1)
            self.assertEqual(cl.canonical_content_digest(rd0), cl.canonical_content_digest(rd1))
            self.assertGreaterEqual(sum(1 for r in rd1.records if r[3] == wex4.CODEC_WBP1), 5)
            for name in rd0.by_name:
                self.assertEqual(rd0.tensor(name), rd1.tensor(name))

        # Round-trip back via inverse permutation restores exact wex4.py verify content_digest
        with open(perm_path, 'r', encoding='utf-8') as f:
            pinfo = json.load(f)
        with open(inv_path, 'w', encoding='utf-8') as f:
            json.dump({'record_order': pinfo['record_inv_perm']}, f)
        cl.cluster_layout(out, back, inv_path)
        rc2, d_back, _, _ = _run_wex4_verify(back)
        self.assertEqual(rc2, 0)
        self.assertEqual(d_back, d_orig)

    def test_wnr4_container_roundtrip_and_refusal(self):
        wnr4_dll = _find_dll('wnr4_tools.dll')
        wex4_dll = _find_dll('wex4_tools.dll')
        if not (wnr4_dll and wex4_dll):
            self.skipTest('wex4_tools.dll / wnr4_tools.dll not built in wex4/out/')
        import wnr4mx  # noqa: E402

        raw_src = self._p('wnr4_raw.wex4')
        model_path = self._p('mx.wnm4')
        wnr4_src = self._p('wnr4_orig.wex4')
        wnr4_out = self._p('wnr4_clustered.wex4')
        wnr4_back = self._p('wnr4_restored.wex4')
        wnr4_id = self._p('wnr4_ident.wex4')
        cmap_path = self._p('wnr4_comm.json')
        perm_path = self._p('wnr4_perm.json')
        inv_path = self._p('wnr4_inv.json')
        id_map_path = self._p('wnr4_id_map.json')

        # Use larger slabs (~40 KB) so WNR4 compresses strictly smaller than align(decoded)
        self._build_raw_expert_container(raw_src, layers=2, experts=8, seed=20261204,
                                         shapes=[(64, 12), (64, 12), (64, 12)])
        lib = wnr4mx.Lib(wnr4_dll)
        with open(os.devnull, 'w', encoding='utf-8') as devnull:
            wnr4mx.train(raw_src, model_path, lib, pb=1, cz=True, every=1, log=devnull)
            wnr4mx.pack(raw_src, wnr4_src, model_path, lib, G=32, cz=True, jobs=2, log=devnull)

        with open(wnr4_src, 'rb') as f:
            rd_check = wex4.Reader(f)
            self.assertGreater(sum(1 for r in rd_check.records if r[3] == wex4.CODEC_WNR4), 0,
                               'test fixture must contain real CODEC_WNR4 records')

        rc0, d_orig, _, err0 = _run_wex4_verify(wnr4_src, dll=wex4_dll)
        self.assertEqual(rc0, 0, err0)

        comms = [[e % 4 for e in range(8)] for _ in range(2)]
        with open(cmap_path, 'w', encoding='utf-8') as f:
            json.dump({'layers': 2, 'experts': 8, 'communities': comms}, f)

        # 1. Refusal without --wnr4-dll when WNR4 EXPERT records must change owner
        with self.assertRaises(wex4.FormatError):
            cl.cluster_layout(wnr4_src, wnr4_out, cmap_path, dll_path=wex4_dll)

        # 2. Identity permutation works on WNR4 WITHOUT --wnr4-dll (zero re-encoding!)
        with open(wnr4_src, 'rb') as f:
            nr = len(wex4.Reader(f).records)
        with open(id_map_path, 'w', encoding='utf-8') as f:
            json.dump({'record_order': list(range(nr))}, f)
        res_id = cl.cluster_layout(wnr4_src, wnr4_id, id_map_path, dll_path=wex4_dll, index_last=True)
        self.assertEqual(res_id['reencoded_records'], 0)
        rc_id, d_id, _, err_id = _run_wex4_verify(wnr4_id, dll=wex4_dll)
        self.assertEqual(rc_id, 0, err_id)
        self.assertEqual(d_id, d_orig)

        # 3. Direct clustering of WNR4 container with --wnr4-dll preserves codec-8, flags, required_features,
        #    improves contiguity to 0-byte gaps, passes wex4.py verify, and matches canonical content digest
        res = cl.cluster_layout(wnr4_src, wnr4_out, cmap_path, perm_out=perm_path,
                                dll_path=wex4_dll, wnr4_dll=wnr4_dll)
        self.assertEqual(res['after_stats']['runs'], res['after_stats']['groups'])
        self.assertEqual(res['after_stats']['mean_gap_bytes'], 0.0)

        rc1, _, _, err1 = _run_wex4_verify(wnr4_out, dll=wex4_dll)
        self.assertEqual(rc1, 0, err1)

        clib = wex4.CLib(wex4_dll)
        with open(wnr4_src, 'rb') as f0, open(wnr4_out, 'rb') as f1:
            rd0, rd1 = wex4.Reader(f0, clib), wex4.Reader(f1, clib)
            self.assertEqual(rd0.required, rd1.required)
            self.assertTrue(rd1.required & wex4.REQ_WNR4_EXPERT)
            self.assertGreater(sum(1 for r in rd1.records if r[3] == wex4.CODEC_WNR4), 0)
            self.assertEqual(cl.canonical_content_digest(rd0), cl.canonical_content_digest(rd1))
            for name in rd0.by_name:
                self.assertEqual(rd0.tensor(name), rd1.tensor(name))

        # 4. Inverse permutation restores exact original wex4.py verify table-order content_digest
        with open(perm_path, 'r', encoding='utf-8') as f:
            pinfo = json.load(f)
        with open(inv_path, 'w', encoding='utf-8') as f:
            json.dump({'record_order': pinfo['record_inv_perm']}, f)
        cl.cluster_layout(wnr4_out, wnr4_back, inv_path, dll_path=wex4_dll, wnr4_dll=wnr4_dll)
        rc2, d_back, _, err2 = _run_wex4_verify(wnr4_back, dll=wex4_dll)
        self.assertEqual(rc2, 0, err2)
        self.assertEqual(d_back, d_orig)

    def test_wrg1_binary_graph_and_corruption_refusal(self):
        src = self._p('wrg_src.wex4')
        out = self._p('wrg_out.wex4')
        wrg = self._p('graph.wrg1')
        bad = self._p('bad.wrg1')

        self._build_raw_expert_container(src, layers=2, experts=8, seed=20261205)
        comms = [[e % 4 for e in range(8)] for _ in range(2)]
        gods = [[(e * 37) % 100 for e in range(8)] for _ in range(2)]
        blob = _make_wrg1(2, 8, comms, gods, num_comms=4, active_comm=1)
        with open(wrg, 'wb') as f:
            f.write(blob)

        res = cl.cluster_layout(src, out, wrg)
        self.assertEqual(res['reencoded_records'], 0)
        self.assertEqual(res['after_stats']['runs'], res['after_stats']['groups'])
        self.assertEqual(res['after_stats']['mean_gap_bytes'], 0.0)
        rc, _, _, err = _run_wex4_verify(out)
        self.assertEqual(rc, 0, err)

        # Corrupted checksum refused
        mut = bytearray(blob)
        mut[40] ^= 0x01
        with open(bad, 'wb') as f:
            f.write(mut)
        with self.assertRaises(wex4.FormatError):
            cl.load_wrg1(bad)

        # Truncated WRG1 refused
        with open(bad, 'wb') as f:
            f.write(blob[:-5])
        with self.assertRaises(wex4.FormatError):
            cl.load_wrg1(bad)

        # Bad magic refused
        mut2 = bytearray(blob)
        mut2[0] = ord('X')
        with open(bad, 'wb') as f:
            f.write(mut2)
        with self.assertRaises(wex4.FormatError):
            cl.load_wrg1(bad)

    def test_invalid_permutations_refused(self):
        rng = random.Random(20261206)
        src = self._p('perm_src.wex4')
        out = self._p('perm_out.wex4')
        bad_map = self._p('bad_map.json')

        T = wex4.Tensor
        b0 = bytes(rng.getrandbits(8) for _ in range(4096))
        b1 = bytes(rng.getrandbits(8) for _ in range(8192))
        recs = [
            wex4.Record([T('a', 'U8', (4096,), 4096)], 4096, lambda d=b0: d),
            wex4.Record([T('split', 'U8', (8192,), 8192)], 4096, lambda d=b1[:4096]: d, parts=2),
            wex4.Record([], 4096, lambda d=b1[4096:]: d),
            wex4.Record([T('c', 'U8', (4096,), 4096)], 4096, lambda d=b0: d),
        ]
        wex4.write(src, recs)

        bad_orders = [
            [0, 1, 2],            # missing record 3
            [0, 1, 2, 2],         # duplicate record 2
            [0, 1, 2, 99],        # out-of-range record
            [0, 1, 2, -1],        # negative record index
            [1, 0, 2, 3],         # breaks split-tensor group (1, 2)
            [0, 2, 1, 3],         # reverses split-tensor continuation order
        ]
        for order in bad_orders:
            with open(bad_map, 'w', encoding='utf-8') as f:
                json.dump({'record_order': order}, f)
            with self.assertRaises(wex4.FormatError, msg=f'should refuse {order}'):
                cl.cluster_layout(src, out, bad_map)

        # Same input and output path refused
        with open(bad_map, 'w', encoding='utf-8') as f:
            json.dump({'record_order': [0, 1, 2, 3]}, f)
        with self.assertRaises(wex4.FormatError):
            cl.cluster_layout(src, src, bad_map)

    def test_cli_exit_codes(self):
        src = self._p('cli_src.wex4')
        out = self._p('cli_out.wex4')
        cmap = self._p('cli_map.json')
        bad_map = self._p('cli_bad.json')

        self._build_raw_expert_container(src, layers=1, experts=4, seed=20261207)
        with open(cmap, 'w', encoding='utf-8') as f:
            json.dump({'layers': 1, 'experts': 4, 'communities': [[1, 0, 1, 0]]}, f)
        with open(bad_map, 'w', encoding='utf-8') as f:
            json.dump({'record_order': [0, 0, 1]}, f)

        # Usage error -> exit 2
        done = _run_cli()
        self.assertEqual(done.returncode, 2)
        done = _run_cli(src, out, '--unknown-flag')
        self.assertEqual(done.returncode, 2)

        # Refused -> exit 1
        done = _run_cli(src, out, '--map', bad_map)
        self.assertEqual(done.returncode, 1)
        self.assertIn('REFUSED:', done.stdout)

        # Valid -> exit 0
        done = _run_cli(src, out, '--map', cmap)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertIn('canonical content digest', done.stdout)
        rc, _, _, _ = _run_wex4_verify(out)
        self.assertEqual(rc, 0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
