# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
"""WNR4 MXFP4 / NVFP4 EXPERT records (wnr4/wnr4.h) in a WEX4 container. Standard library + ctypes;
the codec is the DLL of wnr4/tools/wnr4_tools.c (--dll).

    python -I wnr4mx.py train RAW.wex4 MODEL.wnm4 --dll D [--pb 1|5] [--cz] [--every K]
    python -I wnr4mx.py pack RAW.wex4 OUT.wex4 --model MODEL.wnm4 --dll D [--G 32] [--cz] [--jobs N]
    python -I wnr4mx.py verify OUT.wex4 [--source RAW.wex4] --dll D [--jobs N]

RAW.wex4 is a WEX4 container whose records are all RAW with EXPERT-flagged MXFP4 (kind 0) or NVFP4 (kind 1)
records. Packed files set required_features bit 2 (REQ_WNR4_EXPERT = 0x4), plus bit 0 (REQ_VALUE_EXACT = 0x1)
when --cz is used. Every coded record is decoded back and checked before publishing.
"""
import concurrent.futures
import contextlib
import ctypes
import os
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wex4  # noqa: E402
from wex4 import need  # noqa: E402
from wnr4gg import Progress  # noqa: E402

CODEC_WNR4 = wex4.CODEC_WNR4
BLOB_WNM4 = wex4.BLOB_WNM4
KIND_MX, KIND_NV = 0, 1
FLAG_CZ = 0x08

_CZ_TABLE = bytes((0 if (b & 15) == 8 else (b & 15)) | (0 if (b >> 4) == 8 else (b & 0xf0)) for b in range(256))


def _default_jobs(jobs=None):
    if jobs is not None:
        need(jobs >= 1, '--jobs must be >= 1')
        return jobs
    return max(1, min(os.cpu_count() or 1, 16))


def canonical_zero(slab, geo):
    """Return a copy of slab with every FP4 -0 nibble (8) in its 3 weight regions mapped to +0 (0)."""
    w0, w1, w2 = geo['woff']
    n0, n1, n2 = geo['cells'][0] * 16, geo['cells'][1] * 16, geo['cells'][2] * 16
    if w1 == w0 + n0 and w2 == w1 + n1:
        end = w0 + n0 + n1 + n2
        return slab[:w0] + slab[w0:end].translate(_CZ_TABLE) + slab[end:]
    out = bytearray(slab)
    for m in range(3):
        off = geo['woff'][m]
        n = geo['cells'][m] * 16
        out[off:off + n] = slab[off:off + n].translate(_CZ_TABLE)
    return bytes(out)


class Lib:
    """wnr4/tools/wnr4_tools.c through ctypes."""

    def __init__(self, path):
        lib = ctypes.CDLL(os.path.abspath(path))
        need(hasattr(lib, 'wnr4t_abi'), f'{path}: not a wnr4_tools library')
        P, B, U32, SZ, I = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_int
        lib.wnr4t_abi.restype = U32
        need(lib.wnr4t_abi() == 1, 'wnr4_tools ABI')
        lib.wnr4t_counts_words.restype = SZ
        lib.wnr4t_counts_words.argtypes = [U32, U32]
        lib.wnr4t_model_bytes.restype = SZ
        lib.wnr4t_model_bytes.argtypes = [U32, U32]
        lib.wnr4t_prepare.restype = U32
        lib.wnr4t_prepare.argtypes = [P, B, B, I, P]
        lib.wnr4t_count.restype = I
        lib.wnr4t_count.argtypes = [P, B, U32, P]
        lib.wnr4t_build.restype = U32
        lib.wnr4t_build.argtypes = [U32, U32, P, B]
        lib.wnr4t_model_open.restype = P
        lib.wnr4t_model_open.argtypes = [B, SZ]
        lib.wnr4t_model_close.argtypes = [P]
        lib.wnr4t_model_id.restype = U32
        lib.wnr4t_model_id.argtypes = [P]
        lib.wnr4t_encode.restype = SZ
        lib.wnr4t_encode.argtypes = [P, P, B, U32, U32, U32, B, SZ]
        lib.wnr4t_decode.restype = U32
        lib.wnr4t_decode.argtypes = [P, P, B, SZ, U32, B, I]
        self.has_decode_direct = hasattr(lib, 'wnr4t_decode_direct')
        if self.has_decode_direct:
            lib.wnr4t_decode_direct.restype = U32
            lib.wnr4t_decode_direct.argtypes = [P, P, B, SZ, U32, B, I]
        self.has_decode_batch = hasattr(lib, 'wnr4t_decode_batch')
        if self.has_decode_batch:
            lib.wnr4t_decode_batch.restype = I
            lib.wnr4t_decode_batch.argtypes = [P, P, I, P, P, P, P, P, I]
        self.lib, self.models = lib, {}

    def model(self, blob):
        """(handle, id, kind) of a WNM4 kind 0 (MX) or 1 (NV) blob; opened once per process."""
        if blob not in self.models:
            m = self.lib.wnr4t_model_open(blob, len(blob))
            need(m, 'not a WNM4 kind-0 (MX) or kind-1 (NV) model blob')
            ident = self.lib.wnr4t_model_id(m)
            kind = struct.unpack_from('<I', blob, 8)[0]
            self.models[blob] = m, ident, kind
        return self.models[blob]

    def prepare(self, geo_arr, src, cz=False):
        coded = ctypes.create_string_buffer(len(src))
        mapped = ctypes.c_uint64(0)
        flags = self.lib.wnr4t_prepare(geo_arr, src, coded, int(bool(cz)), ctypes.byref(mapped))
        need(flags != 0xffffffff, 'wnr4t_prepare failed')
        return flags, coded.raw, mapped.value

    def decode(self, model, geo_arr, rec, decoded, owner, threads=4):
        out = ctypes.create_string_buffer(decoded)
        fn = self.lib.wnr4t_decode_direct if self.has_decode_direct else self.lib.wnr4t_decode
        err = fn(model, geo_arr, rec, len(rec), owner, out, threads)
        return err, out.raw

    def decode_batch(self, model, geo_arr, recs, decoded, owners, threads=4):
        """Decode n records of one geometry in one OpenMP parallel call; returns list of (err, bytes)."""
        n = len(recs)
        if not n:
            return []
        if not self.has_decode_batch or n == 1:
            return [self.decode(model, geo_arr, recs[i], decoded, owners[i], threads) for i in range(n)]
        rec_bufs = [ctypes.c_char_p(r) for r in recs]
        rec_ptrs = (ctypes.c_void_p * n)(*(ctypes.cast(b, ctypes.c_void_p).value for b in rec_bufs))
        totals = (ctypes.c_size_t * n)(*(len(r) for r in recs))
        own_arr = (ctypes.c_uint32 * n)(*owners)
        out_bufs = [ctypes.create_string_buffer(decoded) for _ in range(n)]
        out_ptrs = (ctypes.c_void_p * n)(*(ctypes.addressof(b) for b in out_bufs))
        status = (ctypes.c_uint32 * n)()
        self.lib.wnr4t_decode_batch(model, geo_arr, n, rec_ptrs, totals, own_arr, out_ptrs, status, threads)
        return [(int(status[i]), out_bufs[i].raw) for i in range(n)]


def geo_array(geo):
    return (ctypes.c_uint32 * 13)(geo['kind'], *geo['scount'], *geo['scols'], *geo['soff'], *geo['woff'])


def geometry(rd, r):
    """(geo_dict, geo_array) for an EXPERT record, or None for non-EXPERT records."""
    if not (rd.records[r][4] & wex4.REC_EXPERT):
        return None
    g = rd.expert_geometry(r)
    return g, geo_array(g)


class Reader(wex4.Reader):
    """wex4.Reader that decodes EXPERT codec-8 records of kind MX (0) or NV (1) using wnr4_tools."""

    def __init__(self, f, lib, threads=4):
        self.lib, self.threads = lib, threads
        super().__init__(f)

    def record(self, r, verify=True):
        offset, stored, decoded, codec, flags, blob, owner, first, count, digest, _ = self.records[r]
        if codec != CODEC_WNR4 or not (flags & wex4.REC_EXPERT):
            return super().record(r, verify)
        need(self.required & wex4.REQ_WNR4_EXPERT, f'record {r}: EXPERT codec 8 requires REQ_WNR4_EXPERT')
        need(blob and self.blobs[blob - 1][0] == BLOB_WNM4, f'record {r}: codec 8 without a WNM4 blob')
        model, ident, mkind = self.lib.model(self.blob(blob - 1, verify))
        need(ident == self.blobs[blob - 1][1], 'WNM4 blob id is not its model id')
        data = self.stored(r)
        need(not verify or wex4.sha256(data) == digest, 'record hash mismatch')
        g, garr = geometry(self, r)
        need(mkind == g['kind'] and data[12] == g['kind'], f'record {r}: WNR4 kind mismatch')
        need(bool(data[13] & FLAG_CZ) == bool(flags & wex4.REC_VALUE_EXACT), f'record {r}: CZ flag mismatch')
        err, out = self.lib.decode(model, garr, data, decoded, owner, self.threads)
        need(err == 0, f'record {r}: WNR4 record rejected (error bits {err})')
        return out


def train(src, out, lib, pb=1, cz=False, every=1, log=sys.stderr):
    """Trains a WNM4 kind-0 (MX) or kind-1 (NV) model on every K-th EXPERT record of RAW container src."""
    need(pb in (1, 5), '--pb must be 1 or 5')
    need(every >= 1, '--every must be >= 1')
    with open(src, 'rb') as f:
        rd = wex4.Reader(f)
        need(all(x[3] == wex4.CODEC_RAW for x in rd.records), 'the source must be a RAW container')
        experts = [r for r in range(len(rd.records)) if rd.records[r][4] & wex4.REC_EXPERT]
        need(experts, 'no EXPERT record')
        kinds = {rd.expert_geometry(r)['kind'] for r in experts}
        need(len(kinds) == 1, 'mixed MXFP4 and NVFP4 EXPERT records')
        kind = next(iter(kinds))
        picked = experts[::every]
        counts = (ctypes.c_uint64 * lib.lib.wnr4t_counts_words(kind, pb))()
        prog = Progress('train', len(picked), log, tag='wnr4mx')
        for r in picked:
            _, garr = geometry(rd, r)
            data = rd.record(r)
            _, coded, _ = lib.prepare(garr, data, cz)
            need(lib.lib.wnr4t_count(garr, coded, pb, counts) == 0, f'record {r}: wnr4t_count failed')
            prog.step(len(data))
    nbytes = lib.lib.wnr4t_model_bytes(kind, pb)
    blob = ctypes.create_string_buffer(nbytes)
    ident = lib.lib.wnr4t_build(kind, pb, counts, blob)
    need(ident != 0, 'wnr4t_build failed')
    lib.model(blob.raw)
    with open(out + '.partial', 'wb') as f:
        f.write(blob.raw)
    os.replace(out + '.partial', out)
    kname = 'NV' if kind else 'MX'
    print(f'[wnr4mx] {kname} pb={pb} model {ident:#010x} ({len(blob.raw):,} B) from {len(picked)} experts -> {out}',
          file=log, flush=True)
    return ident


def pack(src, out, model_path, lib, G=32, cz=False, log=sys.stderr, jobs=None):
    """Writes OUT: src with EXPERT records of the model's kind coded as codec 8 where smaller. Returns root hash."""
    need(1 <= G <= 4096, 'G must be 1..4096')
    njobs = _default_jobs(jobs)
    with open(model_path, 'rb') as f:
        blob = f.read()
    model, ident, mkind = lib.model(blob)
    with open(src, 'rb') as f:
        rd = wex4.Reader(f)
        need(all(x[3] == wex4.CODEC_RAW for x in rd.records), 'the source must be a RAW container')
        blobs = [(b[0], b[1], rd.blob(i)) for i, b in enumerate(rd.blobs)] + [(BLOB_WNM4, ident, blob)]
        nrec = len(rd.records)
        geos = [geometry(rd, r) if (rd.records[r][4] & wex4.REC_EXPERT) else None for r in range(nrec)]
        codes = [bool(g is not None and g[0]['kind'] == mkind) for g in geos]
        need(any(codes), f'no {"NV" if mkind else "MX"} EXPERT record')
        prog = Progress('pack', nrec, log, tag='wnr4mx')
        done = [0, 0, 0, 0]   # coded count, raw bytes, stored bytes, cz mapped
        decode_threads = 1 if njobs > 1 else 4

        def encode_one(r, data):
            g, garr = geos[r]
            owner = rd.records[r][6]
            cap = wex4.align(len(data)) - wex4.PAGE
            if cap <= 0:
                return None, 0
            rflags, coded_slab, mapped = lib.prepare(garr, data, cz)
            buf = ctypes.create_string_buffer(cap)
            n = lib.lib.wnr4t_encode(model, garr, coded_slab, rflags, owner, G, buf, cap)
            if not n:
                return None, 0
            coded_rec = buf.raw[:n]
            expected = (coded_slab if g['kind'] == KIND_NV else canonical_zero(data, g)) if cz else data
            err, back = lib.decode(model, garr, coded_rec, len(data), owner, threads=decode_threads)
            need(err == 0 and back == expected, f'record {r}: decoded bytes differ from expected')
            return coded_rec, mapped

        def show(nbytes):
            prog.step(nbytes, f'  coded {done[0]}, {done[2] / max(done[1], 1):.4f} of raw' if done[0] else '')

        # Keep bounded streaming memory while running C encode/verify across worker threads (ctypes releases the GIL).
        max_inflight_bytes = 256 * 1024 * 1024
        max_inflight = max(2, njobs * 2)
        pending_data, pending_fut = {}, {}
        inflight_bytes = [0]
        next_submit = [0]
        last = [None, None]

        pool_cm = concurrent.futures.ThreadPoolExecutor(max_workers=njobs) if (njobs > 1 and sum(codes) > 1) \
            else contextlib.nullcontext()
        with pool_cm as pool:
            def fill_window():
                if pool is None:
                    return
                while next_submit[0] < nrec and len(pending_data) < max_inflight and \
                        (not pending_data or inflight_bytes[0] < max_inflight_bytes):
                    idx = next_submit[0]
                    next_submit[0] += 1
                    data = rd.record(idx)
                    pending_data[idx] = data
                    inflight_bytes[0] += len(data)
                    if codes[idx]:
                        pending_fut[idx] = pool.submit(encode_one, idx, data)

            def read(r):
                fill_window()
                if r in pending_data:
                    data = pending_data.pop(r)
                    inflight_bytes[0] -= len(data)
                else:
                    data = rd.record(r)
                last[:] = [r, data]
                if not codes[r]:
                    show(len(data))
                return data

            def encode(r):
                need(last[0] == r, 'record order')
                data = last[1]
                if r in pending_fut:
                    coded_rec, mapped = pending_fut.pop(r).result()
                else:
                    coded_rec, mapped = encode_one(r, data)
                fill_window()
                if coded_rec:
                    done[0] += 1
                    done[1] += wex4.align(len(data))
                    done[2] += len(coded_rec)
                    done[3] += mapped
                show(len(data))
                return coded_rec

            records = []
            for r, (_, _, decoded, _, flags, _, owner, first, count, _, _) in enumerate(rd.records):
                tensors = [wex4.Tensor(t[0], t[1], t[3], t[7]) for t in rd.tensors[first:first + count]]
                code = codes[r]
                rec_flags = (flags | wex4.REC_VALUE_EXACT) if (code and cz) else flags
                records.append(wex4.Record(tensors, decoded, lambda r=r: read(r),
                                           ('pre', CODEC_WNR4, lambda r=r: encode(r)) if code else 'raw',
                                           rec_flags, owner, len(blobs) if code else 0,
                                           rd.tensors[first][5] if count else 1))
            empty = [wex4.Tensor(t[0], t[1], t[3], 0) for t in rd.tensors[rd.data_tensors:]]
            required = rd.required | wex4.REQ_WNR4_EXPERT | (wex4.REQ_VALUE_EXACT if cz else 0)
            root = wex4.write(out, records, blobs, empty, rd.meta, rd.layers, rd.experts, required, rd.optional)
    print(f'[wnr4mx] {out}: {done[0]} experts coded, {done[2]:,} of {done[1]:,} B '
          f'({done[2] / max(done[1], 1):.4f}){f", {done[3]:,} -0 mapped" if cz else ""}; root {root.hex()}',
          file=log, flush=True)
    return root


def verify(path, lib, source=None, log=sys.stderr, jobs=None):
    """Decodes every record of path (every hash checked); with source, compares index and every record."""
    njobs = _default_jobs(jobs)
    with open(path, 'rb') as f, (open(source, 'rb') if source else contextlib.nullcontext()) as g:
        rd = Reader(f, lib, threads=njobs)
        src = wex4.Reader(g) if g else None
        if src:
            nb = len(src.blobs)
            need(rd.tensors == src.tensors and rd.meta == src.meta and
                 (rd.optional, rd.layers, rd.experts) == (src.optional, src.layers, src.experts),
                 'tensor table, metadata or header words differ from the source')
            need([b[:2] + b[3:5] for b in rd.blobs[:nb]] == [b[:2] + b[3:5] for b in src.blobs] and
                 all(b[0] == BLOB_WNM4 for b in rd.blobs[nb:]), 'blobs differ from the source')
            need([x[2:3] + (x[4] & ~wex4.REC_VALUE_EXACT,) + x[6:9] for x in rd.records] ==
                 [x[2:3] + (x[4] & ~wex4.REC_VALUE_EXACT,) + x[6:9] for x in src.records],
                 'record entries differ from the source')
        for i in range(len(rd.blobs)):
            rd.blob(i)
        coded = sum(x[3] == CODEC_WNR4 for x in rd.records)
        prog = Progress('verify', len(rd.records), log, tag='wnr4mx')
        batch_cap = max(8, min(64, njobs * 2))
        batch_bytes_cap = 128 * 1024 * 1024
        geo_cache = {}
        r, nrec = 0, len(rd.records)
        while r < nrec:
            rec0 = rd.records[r]
            if not lib.has_decode_batch or rec0[3] != CODEC_WNR4 or not (rec0[4] & wex4.REC_EXPERT):
                data = rd.record(r)
                if src:
                    want = src.record(r)
                    if rec0[3] == CODEC_WNR4 and (rec0[4] & wex4.REC_VALUE_EXACT):
                        want = canonical_zero(want, rd.expert_geometry(r))
                    need(data == want, f'record {r} differs from the source')
                prog.step(len(data))
                r += 1
                continue
            # Batch consecutive codec-8 EXPERT records sharing model blob and geometry into wnr4t_decode_batch.
            need(rd.required & wex4.REQ_WNR4_EXPERT, f'record {r}: EXPERT codec 8 requires REQ_WNR4_EXPERT')
            blob0, decoded0 = rec0[5], rec0[2]
            need(blob0 and rd.blobs[blob0 - 1][0] == BLOB_WNM4, f'record {r}: codec 8 without a WNM4 blob')
            model, ident, mkind = lib.model(rd.blob(blob0 - 1, True))
            need(ident == rd.blobs[blob0 - 1][1], 'WNM4 blob id is not its model id')
            g0 = rd.expert_geometry(r)
            gkey = (g0['kind'], tuple(g0['scount']), tuple(g0['scols']), tuple(g0['soff']), tuple(g0['woff']))
            garr = geo_cache.get(gkey)
            if garr is None:
                garr = geo_array(g0)
                geo_cache[gkey] = garr
            max_batch = max(1, min(batch_cap, batch_bytes_cap // max(decoded0, 1)))
            idxs, stored_list, owners, bflags = [], [], [], []
            while r < nrec and len(idxs) < max_batch:
                rec = rd.records[r]
                if rec[3] != CODEC_WNR4 or not (rec[4] & wex4.REC_EXPERT) or rec[5] != blob0 or rec[2] != decoded0:
                    break
                gr = rd.expert_geometry(r)
                rkey = (gr['kind'], tuple(gr['scount']), tuple(gr['scols']), tuple(gr['soff']), tuple(gr['woff']))
                if rkey != gkey:
                    break
                raw_stored = rd.stored(r)
                need(wex4.sha256(raw_stored) == rec[9], 'record hash mismatch')
                need(mkind == gr['kind'] and raw_stored[12] == gr['kind'], f'record {r}: WNR4 kind mismatch')
                need(bool(raw_stored[13] & FLAG_CZ) == bool(rec[4] & wex4.REC_VALUE_EXACT),
                     f'record {r}: CZ flag mismatch')
                idxs.append(r)
                stored_list.append(raw_stored)
                owners.append(rec[6])
                bflags.append(rec[4])
                r += 1
            decoded_list = lib.decode_batch(model, garr, stored_list, decoded0, owners, threads=njobs)
            for idx, fl, (err, data) in zip(idxs, bflags, decoded_list):
                need(err == 0, f'record {idx}: WNR4 record rejected (error bits {err})')
                if src:
                    want = src.record(idx)
                    if fl & wex4.REC_VALUE_EXACT:
                        want = canonical_zero(want, g0)
                    need(data == want, f'record {idx} differs from the source')
                prog.step(len(data))
        stored = sum(x[1] for x in rd.records)
    print(f'[wnr4mx] {path}: OK, {len(rd.records)} records ({coded} codec 8) decoded'
          f'{", matches source" if src else ""}; stored {stored:,} B of {rd.total_decoded:,} decoded',
          file=log, flush=True)
    return coded


def main(argv):
    flags = ('--dll', '--pb', '--every', '--model', '--G', '--source', '--jobs')
    values = {i + 1 for i, a in enumerate(argv[:-1]) if a in flags}
    pos = [a for i, a in enumerate(argv[2:], 2) if not a.startswith('--') and i not in values]

    def option(name, default=None):
        if name not in argv:
            return default
        i = argv.index(name)
        return argv[i + 1] if i + 1 < len(argv) else default
    want = {'train': 2, 'pack': 2, 'verify': 1}
    if len(argv) < 2 or argv[1] not in want or len(pos) < want[argv[1]] or not option('--dll') or \
            (argv[1] == 'pack' and not option('--model')):
        print(__doc__)
        return 2
    try:
        lib = Lib(option('--dll'))
        jobs = int(option('--jobs')) if option('--jobs') is not None else None
        if argv[1] == 'train':
            train(pos[0], pos[1], lib, int(option('--pb', '1')), '--cz' in argv, int(option('--every', '1')))
        elif argv[1] == 'pack':
            pack(pos[0], pos[1], option('--model'), lib, int(option('--G', '32')), '--cz' in argv, jobs=jobs)
        else:
            verify(pos[0], lib, option('--source'), jobs=jobs)
    except (OSError, ValueError) as error:
        print('REFUSED:', error)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
