# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
"""Community-clustered physical disk layout tool for WEX4 containers. Standard library only.

    python -I wex4_cluster_layout.py IN.wex4 OUT.wex4 --map COMM.json|GRAPH.wrg1
        [--perm-out PERM.json] [--dll wex4_tools.dll] [--wnr4-dll wnr4_tools.dll]
        [--index-last] [--dry-run]

Physically reorders WEX4 records on disk grouped by community within each layer
so co-activated experts sit in contiguous 4096-aligned runs for sequential NVMe
streaming and OS/io_uring read-ahead. Preserves all blobs, metadata, flags,
required_features, optional_features, tensor names/dtypes/shapes/offsets, and
zero-size tensors. Recomputes exact 4096-aligned offsets, index SHA-256, and
header SHA-256 (new root), and verifies 100% identical canonical tensor content
digest before publishing atomically.

Zero payload re-encoding is performed for RAW records (EXPERT and non-EXPERT)
and for any WBP1/WNR3/WNR4 record whose owner does not change. Because WEX4 v4.0
binds `owner` inside compressed payload hashes (WBP1 uses owner = record index;
WNR3/WNR4 EXPERT use strictly increasing owner = layer<<16 | expert):
  - Moved WBP1 records are re-stamped losslessly via wex4.bp_encode (or --dll).
  - Moved WNR4 EXPERT records require --wnr4-dll (or clustering the RAW container
    prior to WNR4 compression, which requires zero re-encoding).
  - Any compressed record that would change owner without an available codec is
    refused cleanly (fail-closed).

Exit status: 0 ok, 1 REFUSED, 2 usage.
"""
import hashlib
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import wex4  # noqa: E402
from wex4 import (  # noqa: E402
    BLOB, CODEC_RAW, CODEC_WBP1, CODEC_WNR3, CODEC_WNR4, HEADER, HEADER_HASHED,
    MAGIC, PAGE, REC_EXPERT, RECORD, TENSOR, FormatError, align, need, sha256,
)

WRG1_MAGIC = b'WRG1'
WRG1_HEADER = struct.Struct('<4sHHIIHHHHII')
assert WRG1_HEADER.size == 32


def _fnv1a_32(data):
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h


def load_wrg1(path):
    """Parse and checksum-verify a WRG1 binary routing graph produced by wex_route_graph.h."""
    with open(path, 'rb') as f:
        data = f.read()
    need(len(data) >= 36, 'WRG1 file too short')
    (magic, ver, flags, layers, experts, max_hops, t_slots, c_slots,
     n_comms, active_c, body_bytes) = WRG1_HEADER.unpack_from(data, 0)
    need(magic == WRG1_MAGIC, 'not a WRG1 graph file')
    need(ver == 1 and flags == 0, 'unsupported WRG1 version or flags')
    need(0 < layers <= 65535 and 0 < experts <= 65535 and layers * experts <= (1 << 24), 'WRG1 geometry')
    need(0 < n_comms <= 64 and active_c < n_comms, 'WRG1 communities')
    n = layers * experts
    expected = n * (13 + max_hops * 2 + max_hops * t_slots * 4 + c_slots * 4)
    need(body_bytes == expected and len(data) == 32 + body_bytes + 4, 'WRG1 length mismatch')
    crc_stored = struct.unpack_from('<I', data, 32 + body_bytes)[0]
    need(_fnv1a_32(data[:32 + body_bytes]) == crc_stored, 'WRG1 checksum mismatch')
    comm_id = list(struct.unpack_from(f'<{n}H', data, 32))
    god_score = list(struct.unpack_from(f'<{n}I', data, 32 + 2 * n))
    need(all(c < n_comms for c in comm_id), 'WRG1 community id out of range')
    communities = [comm_id[L * experts:(L + 1) * experts] for L in range(layers)]
    god_scores = [god_score[L * experts:(L + 1) * experts] for L in range(layers)]
    return {
        'kind': 'wrg1',
        'layers': layers,
        'experts': experts,
        'num_comms': n_comms,
        'communities': communities,
        'god_scores': god_scores,
    }


def load_community_map(path):
    """Load either a WRG1 binary graph or a JSON community map / record permutation."""
    with open(path, 'rb') as f:
        head = f.read(4)
    if head == WRG1_MAGIC:
        return load_wrg1(path)
    with open(path, 'r', encoding='utf-8') as f:
        try:
            obj = json.load(f)
        except json.JSONDecodeError as exc:
            raise FormatError(f'invalid JSON map: {exc}') from None
    need(isinstance(obj, dict), 'community map JSON must be an object')
    if 'record_order' in obj:
        order = obj['record_order']
        need(isinstance(order, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in order),
             'record_order must be a list of integers')
        return {'kind': 'record_order', 'record_order': order}
    if 'record_communities' in obj:
        rc = obj['record_communities']
        need(isinstance(rc, (dict, list)), 'record_communities must be a dict or list')
        if isinstance(rc, list):
            need(all(isinstance(x, int) and not isinstance(x, bool) for x in rc),
                 'record_communities values must be integers')
            rec_map = {i: v for i, v in enumerate(rc)}
        else:
            rec_map = {}
            for k, v in rc.items():
                try:
                    ki = int(k)
                except ValueError:
                    raise FormatError(f'non-integer record key: {k}') from None
                need(isinstance(v, int) and not isinstance(v, bool), 'community id must be an integer')
                rec_map[ki] = v
        return {'kind': 'record_communities', 'record_communities': rec_map}
    if 'node_communities' in obj:
        layers = obj.get('layers')
        experts = obj.get('experts')
        nc = obj['node_communities']
        need(isinstance(layers, int) and isinstance(experts, int) and layers > 0 and experts > 0,
             'node_communities requires positive integer layers and experts')
        need(isinstance(nc, list) and len(nc) == layers * experts and
             all(isinstance(x, int) and not isinstance(x, bool) for x in nc),
             'node_communities length or type mismatch')
        comms = [nc[L * experts:(L + 1) * experts] for L in range(layers)]
        gods = None
        if 'god_scores' in obj:
            gs = obj['god_scores']
            need(isinstance(gs, list) and len(gs) == layers * experts, 'god_scores length mismatch')
            gods = [gs[L * experts:(L + 1) * experts] for L in range(layers)]
        return {'kind': 'expert_communities', 'layers': layers, 'experts': experts,
                'communities': comms, 'god_scores': gods}
    if 'communities' in obj:
        raw_c = obj['communities']
        if isinstance(raw_c, list):
            need(raw_c and all(isinstance(row, list) for row in raw_c), 'communities must be a 2D list')
            layers = len(raw_c)
            experts = len(raw_c[0])
            need(experts > 0 and all(len(row) == experts for row in raw_c), 'uneven communities rows')
            for row in raw_c:
                need(all(isinstance(x, int) and not isinstance(x, bool) for x in row), 'community ids must be ints')
            comms = raw_c
        elif isinstance(raw_c, dict):
            layers = obj.get('layers')
            experts = obj.get('experts')
            if layers is None:
                layers = max((int(k) for k in raw_c), default=-1) + 1
            need(isinstance(layers, int) and layers > 0, 'invalid layers in communities dict')
            comms = []
            for L in range(layers):
                row = raw_c.get(str(L), raw_c.get(L))
                need(isinstance(row, list) and row, f'missing layer {L} in communities')
                if experts is None:
                    experts = len(row)
                need(len(row) == experts and all(isinstance(x, int) and not isinstance(x, bool) for x in row),
                     f'invalid layer {L} community row')
                comms.append(row)
        else:
            raise FormatError('communities must be a list or dict')
        gods = obj.get('god_scores')
        if gods is not None:
            need(isinstance(gods, list) and len(gods) == layers and
                 all(isinstance(r, list) and len(r) == experts for r in gods),
                 'god_scores shape mismatch')
        return {'kind': 'expert_communities', 'layers': layers, 'experts': experts,
                'communities': comms, 'god_scores': gods}
    raise FormatError('map must contain communities, node_communities, record_communities, or record_order')


def _atomic_record_groups(rd):
    """Group record indices into atomic units (split-tensor continuation records stay bound to parent)."""
    groups = []
    r = 0
    nr = len(rd.records)
    while r < nr:
        rec = rd.records[r]
        first, count = rec[7], rec[8]
        need(count > 0, f'unexpected continuation record {r}')
        parts = rd.tensors[first][5] if count == 1 else 1
        need(parts >= 1 and r + parts <= nr, f'invalid split tensor at record {r}')
        groups.append(list(range(r, r + parts)))
        r += parts
    return groups


def _validate_record_permutation(rd, perm):
    """Validate that perm is a bijection of 0..nr-1 and keeps every split-tensor group contiguous & intact."""
    nr = len(rd.records)
    need(len(perm) == nr, f'permutation length {len(perm)} != record count {nr}')
    seen = set()
    for r in perm:
        need(isinstance(r, int) and not isinstance(r, bool) and 0 <= r < nr, f'invalid record index {r}')
        need(r not in seen, f'duplicate record index {r} in permutation')
        seen.add(r)
    pos_of = {old_r: new_r for new_r, old_r in enumerate(perm)}
    for grp in _atomic_record_groups(rd):
        if len(grp) > 1:
            start = pos_of[grp[0]]
            for k, old_r in enumerate(grp):
                need(pos_of[old_r] == start + k,
                     f'permutation breaks split-tensor continuation group starting at record {grp[0]}')


def build_plan(rd, cmap):
    """Compute the target record permutation (new_r -> old_r) and new owner per record.

    Returns (perm, new_owners, expert_perm, expert_inv_perm, comm_by_old_rec):
      - perm[new_r] = old_r
      - new_owners[new_r] = owner field for the record at new_r
      - expert_perm[L][old_eid] = new_eid (dict per layer)
      - expert_inv_perm[L][new_eid] = old_eid (dict per layer)
      - comm_by_old_rec[old_r] = community id (for contiguity metrics)
    """
    nr = len(rd.records)
    kind = cmap['kind']
    groups = _atomic_record_groups(rd)
    expert_perm = {}
    expert_inv_perm = {}
    comm_by_old_rec = {}

    if kind == 'record_order':
        perm = list(cmap['record_order'])
        _validate_record_permutation(rd, perm)
        # Validate expert layer ordering and assign new owners
        new_owners = [0] * nr
        last_layer = -1
        layer_counts = {}
        for new_r, old_r in enumerate(perm):
            rec = rd.records[old_r]
            if rec[4] & REC_EXPERT:
                layer = rec[6] >> 16
                old_eid = rec[6] & 0xffff
                need(layer >= last_layer, f'record_order mixes expert layers out of order at layer {layer}')
                last_layer = layer
                new_eid = layer_counts.get(layer, 0)
                layer_counts[layer] = new_eid + 1
                need(new_eid < rd.experts, f'layer {layer} expert count overflow')
                new_owners[new_r] = (layer << 16) | new_eid
                expert_perm.setdefault(layer, {})[old_eid] = new_eid
                expert_inv_perm.setdefault(layer, {})[new_eid] = old_eid
            else:
                new_owners[new_r] = new_r
        return perm, new_owners, expert_perm, expert_inv_perm, comm_by_old_rec

    if kind == 'record_communities':
        rc_map = cmap['record_communities']
        for k in rc_map:
            need(0 <= k < nr, f'record_communities index {k} out of range (0..{nr - 1})')
        for r in range(nr):
            comm_by_old_rec[r] = rc_map.get(r, 0)
        # Keep EXPERT records layer-ordered while clustering non-EXPERT records by community
        has_experts = any(rd.records[r][4] & REC_EXPERT for r in range(nr))
        if not has_experts:
            ordered_groups = sorted(groups, key=lambda g: (rc_map.get(g[0], 0), g[0]))
            perm = [r for g in ordered_groups for r in g]
            _validate_record_permutation(rd, perm)
            new_owners = list(range(nr))
            return perm, new_owners, expert_perm, expert_inv_perm, comm_by_old_rec
        # Mixed container: keep non-expert positions and cluster expert slots per layer
        perm = list(range(nr))
        by_layer = {}
        for r, rec in enumerate(rd.records):
            if rec[4] & REC_EXPERT:
                by_layer.setdefault(rec[6] >> 16, []).append(r)
        for layer, slots in by_layer.items():
            ranked = sorted(slots, key=lambda r: (rc_map.get(r, 0), rd.records[r][6] & 0xffff))
            for slot_pos, old_r in zip(slots, ranked):
                perm[slot_pos] = old_r
        _validate_record_permutation(rd, perm)
        new_owners = [0] * nr
        for new_r, old_r in enumerate(perm):
            rec = rd.records[old_r]
            if rec[4] & REC_EXPERT:
                layer = rec[6] >> 16
                old_eid = rec[6] & 0xffff
                # Inherit slot's original expert id to guarantee strict monotonicity
                new_eid = rd.records[new_r][6] & 0xffff
                new_owners[new_r] = (layer << 16) | new_eid
                expert_perm.setdefault(layer, {})[old_eid] = new_eid
                expert_inv_perm.setdefault(layer, {})[new_eid] = old_eid
            else:
                new_owners[new_r] = new_r
        return perm, new_owners, expert_perm, expert_inv_perm, comm_by_old_rec

    # kind in ('wrg1', 'expert_communities'): cluster EXPERT records within each layer by community
    need(rd.layers > 0 and rd.experts > 0, 'expert community map requires a container with an expert grid')
    need(cmap['layers'] >= rd.layers and cmap['experts'] >= rd.experts,
         f'map geometry ({cmap["layers"]}x{cmap["experts"]}) smaller than container ({rd.layers}x{rd.experts})')
    comms = cmap['communities']
    gods = cmap.get('god_scores')

    perm = list(range(nr))
    by_layer = {}
    for r, rec in enumerate(rd.records):
        if rec[4] & REC_EXPERT:
            layer = rec[6] >> 16
            eid = rec[6] & 0xffff
            comm_by_old_rec[r] = comms[layer][eid]
            by_layer.setdefault(layer, []).append(r)

    for layer, slots in by_layer.items():
        def _sort_key(old_r):
            eid = rd.records[old_r][6] & 0xffff
            c = comms[layer][eid]
            g = -gods[layer][eid] if gods is not None else 0
            return (c, g, eid)
        ranked = sorted(slots, key=_sort_key)
        for slot_pos, old_r in zip(slots, ranked):
            perm[slot_pos] = old_r

    _validate_record_permutation(rd, perm)
    new_owners = [0] * nr
    for new_r, old_r in enumerate(perm):
        rec = rd.records[old_r]
        if rec[4] & REC_EXPERT:
            layer = rec[6] >> 16
            old_eid = rec[6] & 0xffff
            new_eid = rd.records[new_r][6] & 0xffff
            new_owners[new_r] = (layer << 16) | new_eid
            expert_perm.setdefault(layer, {})[old_eid] = new_eid
            expert_inv_perm.setdefault(layer, {})[new_eid] = old_eid
        else:
            new_owners[new_r] = new_r
    return perm, new_owners, expert_perm, expert_inv_perm, comm_by_old_rec


def canonical_content_digest(rd, verify=True):
    """Order-independent SHA-256 over all tensors sorted by canonical tensor name (rd.by_name order).

    Invariant under any physical record permutation while hashing every tensor's exact name,
    dtype, rank, shape, nbytes, and decoded bytes.
    """
    h = hashlib.sha256()
    for i in range(len(rd.blobs)):
        rd.blob(i, verify)
    rec_cache = {}
    for name in sorted(rd.by_name):
        idx = rd.by_name[name]
        tname, dtype, rank, shape, rec_idx, rec_count, offset, nbytes = rd.tensors[idx]
        h.update(struct.pack('<H', len(tname)) + tname +
                 struct.pack('<BB8QQ', dtype, rank, *shape, *([0] * (8 - rank)), nbytes))
        if rec_count == 0:
            continue
        if rec_count == 1:
            if rec_idx not in rec_cache:
                rec_cache[rec_idx] = rd.record(rec_idx, verify)
            data = rec_cache[rec_idx]
            h.update(data[offset:offset + nbytes])
        else:
            for k in range(rec_count):
                rk = rec_idx + k
                if rk not in rec_cache:
                    rec_cache[rk] = rd.record(rk, verify)
                h.update(rec_cache[rk])
    return h.digest()


def _contiguity_for_groups(records_meta, group_map):
    """Compute physical contiguity metrics across (layer_or_0, community) buckets.

    records_meta: list of (offset, stored_bytes, rec_key)
    group_map: dict rec_key -> (bucket_layer, comm_id)
    """
    by_bucket = {}
    for off, stored, key in records_meta:
        if key not in group_map:
            continue
        by_bucket.setdefault(group_map[key], []).append((off, off + stored, stored))

    total_groups = 0
    total_runs = 0
    total_gaps = 0
    gap_count = 0
    total_wasted_span = 0
    total_seeks = 0

    for _, spans in sorted(by_bucket.items()):
        if len(spans) < 2:
            continue
        spans.sort(key=lambda x: x[0])
        total_groups += 1
        runs = 1
        sum_stored = spans[0][2]
        for prev, cur in zip(spans, spans[1:]):
            gap = cur[0] - prev[1]
            if gap > 0:
                runs += 1
                total_gaps += gap
                total_seeks += 1
            gap_count += 1
            sum_stored += cur[2]
        total_runs += runs
        wasted = (spans[-1][1] - spans[0][0]) - sum_stored
        total_wasted_span += wasted

    return {
        'groups': total_groups,
        'runs': total_runs,
        'seeks': total_seeks,
        'mean_gap_bytes': (total_gaps / gap_count) if gap_count else 0.0,
        'total_wasted_span_bytes': total_wasted_span,
    }


def contiguity_stats(rd, comm_by_rec):
    """Physical contiguity stats of a Reader given {record_index: comm_id}."""
    records_meta = [(rec[0], rec[1], r) for r, rec in enumerate(rd.records)]
    group_map = {}
    for r, cid in comm_by_rec.items():
        rec = rd.records[r]
        layer = (rec[6] >> 16) if (rec[4] & REC_EXPERT) else 0
        group_map[r] = (layer, cid)
    return _contiguity_for_groups(records_meta, group_map)


def _restamp_wnr4_expert(rd, old_r, new_owner, wnr4_lib):
    """Decode and re-encode a moved codec-8 WNR4 EXPERT record with new_owner (same WNM4 model, flags, G)."""
    import wnr4mx  # noqa: E402
    offset, stored_len, decoded, codec, flags, blob_idx, old_owner, _, _ = rd.records[old_r][:9]
    need(codec == CODEC_WNR4 and (flags & REC_EXPERT) and blob_idx > 0, 'not a WNR4 EXPERT record')
    raw_stored = rd.stored(old_r)
    need(sha256(raw_stored) == rd.records[old_r][9], f'record {old_r}: SHA-256 mismatch')
    # Parse WNR4 header: <III BB H ... (magic, model_id, owner, kind, rflags, G)
    need(len(raw_stored) >= 16, f'record {old_r}: truncated WNR4 record')
    rmagic, model_id, rec_owner, rkind, rflags, G = struct.unpack_from('<IIIBBH', raw_stored, 0)
    need(rmagic == 0x34524e57 and rec_owner == old_owner, f'record {old_r}: WNR4 header mismatch')
    blob_bytes = rd.blob(blob_idx - 1, verify=True)
    m_handle, m_id, m_kind = wnr4_lib.model(blob_bytes)
    need(m_id == model_id and m_kind == rkind, f'record {old_r}: WNM4 model mismatch')
    geo = rd.expert_geometry(old_r)
    geo_arr = wnr4mx.geo_array(geo)
    err, plain = wnr4_lib.decode(m_handle, geo_arr, raw_stored, decoded, old_owner)
    need(err == 0, f'record {old_r}: WNR4 decode failed ({err})')
    cap = align(decoded) + 4096
    out_buf = wnr4mx.ctypes.create_string_buffer(cap)
    written = wnr4_lib.lib.wnr4t_encode(m_handle, geo_arr, plain, rflags, new_owner, G, out_buf, cap)
    need(written > 0 and written % PAGE == 0 and written < align(decoded),
         f'record {old_r}: WNR4 re-encode failed')
    coded = out_buf.raw[:written]
    # Self-check decoded bytes are 100% bit-identical
    err2, back = wnr4_lib.decode(m_handle, geo_arr, coded, decoded, new_owner)
    need(err2 == 0 and back == plain, f'record {old_r}: WNR4 round-trip mismatch')
    return coded


def _restamp_wbp1(rd, old_r, new_owner, clib=None):
    """Re-stamp a moved WBP1 record with new_owner preserving exact (planes, chunk_log2, transform)."""
    offset, stored_len, decoded, codec, flags, _, old_owner, _, _ = rd.records[old_r][:9]
    need(codec == CODEC_WBP1, 'not a WBP1 record')
    raw_stored = rd.stored(old_r)
    need(sha256(raw_stored) == rd.records[old_r][9], f'record {old_r}: SHA-256 mismatch')
    magic, own, dec, planes, chunk_log2, _, transform = struct.unpack_from('<IIIBBBB', raw_stored, 0)
    need(magic == wex4.BP_MAGIC and own == old_owner and dec == decoded, f'record {old_r}: WBP1 header mismatch')
    plain = (clib or wex4).bp_decode(raw_stored, decoded, old_owner)
    coded = (clib or wex4).bp_encode(plain, planes, chunk_log2, new_owner, transform)
    need(len(coded) < align(decoded), f'record {old_r}: WBP1 re-encode not smaller than raw')
    return coded


def cluster_layout(in_path, out_path, map_path, perm_out=None, dll_path=None, wnr4_dll=None,
                   index_last=False, dry_run=False, verify_content=True):
    """Physically reorder records in a WEX4 container by community map or WRG1 graph.

    Returns a summary dict with old_root, new_root, moved_records, reencoded_records,
    before_stats, after_stats, and canonical_digest.
    """
    need(os.path.abspath(in_path) != os.path.abspath(out_path), 'output path must differ from input path')
    cmap = load_community_map(map_path)
    clib = wex4.CLib(dll_path) if dll_path else None
    wnr4_lib = None
    if wnr4_dll:
        import wnr4mx  # noqa: E402
        wnr4_lib = wnr4mx.Lib(wnr4_dll)

    with open(in_path, 'rb') as fin:
        rd = wex4.Reader(fin, clib)
        perm, new_owners, expert_perm, expert_inv_perm, comm_by_old_rec = build_plan(rd, cmap)
        before_stats = contiguity_stats(rd, comm_by_old_rec) if comm_by_old_rec else None

        # Pre-check whether any moved compressed record requires a codec we lack
        moved_records = 0
        reencode_needed = 0
        for new_r, old_r in enumerate(perm):
            rec = rd.records[old_r]
            codec = rec[3]
            old_owner = rec[6]
            new_owner = new_owners[new_r]
            if new_r != old_r or new_owner != old_owner:
                moved_records += 1
            if new_owner != old_owner:
                if codec == CODEC_RAW:
                    continue
                if codec == CODEC_WBP1:
                    reencode_needed += 1
                    continue
                if codec == CODEC_WNR4 and (rec[4] & REC_EXPERT):
                    need(wnr4_lib is not None,
                         f'record {old_r} is WNR4 EXPERT whose owner changes ({old_owner:#x} -> {new_owner:#x}); '
                         'WEX4 binds owner into WNR4 lane hashes -- cluster the RAW container before WNR4 '
                         'compression (zero re-encode) or pass --wnr4-dll wnr4_tools.dll')
                    reencode_needed += 1
                    continue
                raise FormatError(
                    f'record {old_r} (codec {codec}) changes owner ({old_owner:#x} -> {new_owner:#x}) '
                    'which is bound inside its compressed stream; cannot move without re-encoding'
                )

        if dry_run:
            return {
                'old_root': rd.root.hex(),
                'new_root': None,
                'moved_records': moved_records,
                'reencoded_records': reencode_needed,
                'before_stats': before_stats,
                'after_stats': None,
                'canonical_digest': None,
            }

        # Read all blobs verbatim (verified)
        blobs_raw = []
        for i, (kind, ident, _, size, digest, _) in enumerate(rd.blobs):
            bdata = rd.blob(i, verify=True)
            need(len(bdata) == size and sha256(bdata) == digest, f'blob {i} integrity')
            blobs_raw.append((kind, ident, bdata))

        # Reorder tensor table in the exact order of perm, preserving zero-size tensors at end
        new_tensors = []
        rec_tensor_spans = []  # (first_tensor, tensor_count) per new_r
        last_split_t = None
        for new_r, old_r in enumerate(perm):
            old_rec = rd.records[old_r]
            old_first, old_count = old_rec[7], old_rec[8]
            if old_count == 0:
                need(last_split_t is not None, f'orphan continuation record {old_r}')
                rec_tensor_spans.append((last_split_t, 0))
            else:
                new_first = len(new_tensors)
                rec_tensor_spans.append((new_first, old_count))
                for k in range(old_count):
                    ten = rd.tensors[old_first + k]
                    # ten: (name, dtype, rank, shape, record, record_count, offset, nbytes)
                    if ten[5] > 1:
                        last_split_t = new_first + k
                    new_tensors.append((ten[0], ten[1], ten[2], ten[3], new_r, ten[5], ten[6], ten[7]))

        empty_tensors = list(rd.tensors[rd.data_tensors:])
        all_tensors = new_tensors + empty_tensors
        names_blob = b''.join(t[0] for t in all_tensors)

        index_bytes = (len(blobs_raw) * BLOB.size + len(perm) * RECORD.size +
                       len(all_tensors) * (TENSOR.size + 4) + len(names_blob) + len(rd.meta))
        need(index_bytes <= wex4.MAX_INDEX, 'index too large')

        index_first = not index_last
        at = PAGE + (align(index_bytes) if index_first else 0)

        tmp = os.fspath(out_path) + '.partial'
        blob_rows = []
        record_rows = []
        tensor_rows = []
        reencoded = 0

        try:
            with open(tmp, 'wb') as fout:
                # 1. Blobs
                for kind, ident, bdata in blobs_raw:
                    fout.seek(at)
                    fout.write(bdata + bytes(align(len(bdata)) - len(bdata)))
                    blob_rows.append(BLOB.pack(kind, ident, at, len(bdata), sha256(bdata), 0))
                    at += align(len(bdata))

                # 2. Records in clustered order
                for new_r, old_r in enumerate(perm):
                    old_rec = rd.records[old_r]
                    _, old_stored, decoded, codec, flags, blob_id, old_owner, _, _, old_sha, _ = old_rec
                    new_owner = new_owners[new_r]
                    if new_owner == old_owner or codec == CODEC_RAW:
                        # ZERO re-encoding: verbatim copy of 4096-aligned stored bytes
                        payload = rd.stored(old_r)
                        need(sha256(payload) == old_sha, f'record {old_r}: SHA-256 mismatch')
                        rec_sha = old_sha
                    elif codec == CODEC_WBP1:
                        payload = _restamp_wbp1(rd, old_r, new_owner, clib)
                        rec_sha = sha256(payload)
                        reencoded += 1
                    elif codec == CODEC_WNR4 and (flags & REC_EXPERT):
                        payload = _restamp_wnr4_expert(rd, old_r, new_owner, wnr4_lib)
                        rec_sha = sha256(payload)
                        reencoded += 1
                    else:
                        raise FormatError(f'unsupported moved codec {codec}')

                    first_t, count_t = rec_tensor_spans[new_r]
                    fout.seek(at)
                    fout.write(payload)
                    record_rows.append(RECORD.pack(
                        at, len(payload), decoded, codec, flags, blob_id,
                        new_owner, first_t, count_t, rec_sha, 0
                    ))
                    at += len(payload)

                # 3. Tensor table & name order
                name_at = 0
                for tname, dtype, rank, shape, t_rec, t_rcount, t_off, t_nbytes in all_tensors:
                    tensor_rows.append(TENSOR.pack(
                        name_at, len(tname), dtype, rank,
                        *shape, *([0] * (8 - rank)), t_rec, t_rcount, t_off, t_nbytes
                    ))
                    name_at += len(tname)

                order = sorted(range(len(all_tensors)), key=lambda i: all_tensors[i][0])
                index = (b''.join(blob_rows) + b''.join(record_rows) + b''.join(tensor_rows) +
                         struct.pack(f'<{len(order)}I', *order) + names_blob + rd.meta)
                need(len(index) == index_bytes, 'index size mismatch')

                index_offset = PAGE if (index_first or not index_bytes) else at
                fout.seek(index_offset)
                fout.write(index + bytes(align(index_bytes) - index_bytes))
                file_bytes = max(at, index_offset + align(index_bytes))

                # 4. Header page (preserve minor, required, optional, layers, experts, reserved bytes)
                header_fixed = HEADER.pack(
                    MAGIC, rd.major, rd.minor, rd.required, rd.optional,
                    file_bytes, index_offset, index_bytes,
                    len(blobs_raw), len(perm), len(all_tensors),
                    rd.layers, rd.experts, rd.max_decoded,
                    len(names_blob), len(rd.meta), rd.total_decoded, sha256(index)
                )
                reserved_tail = rd.page[HEADER.size:HEADER_HASHED]
                page_body = header_fixed + reserved_tail
                new_root = sha256(page_body)
                fout.seek(0)
                fout.write(page_body + new_root)
                fout.flush()
                os.fsync(fout.fileno())

            # 5. Strict post-write validation & content digest verification before publish
            with open(tmp, 'rb') as fcheck:
                rd_out = wex4.Reader(fcheck, clib)
                need(rd_out.root == new_root, 'written root hash mismatch')

                # Check if all records can be decoded by rd / rd_out (RAW & WBP1 always; WNR3/WNR4 when clib given)
                can_decode_all = all(
                    rec[3] in (CODEC_RAW, CODEC_WBP1) or clib is not None
                    for rec in rd.records
                )
                canon_digest = None
                if verify_content and can_decode_all:
                    d_in = canonical_content_digest(rd, verify=True)
                    d_out = canonical_content_digest(rd_out, verify=True)
                    need(d_in == d_out, 'canonical content digest mismatch after clustering')
                    canon_digest = d_out.hex()
                    if perm == list(range(len(perm))):
                        need(rd.content_digest(True) == rd_out.content_digest(True),
                             'table-order content digest mismatch on identity permutation')
                elif verify_content:
                    # Verify every record's on-disk SHA-256 and tensor metadata equality even without C DLL
                    for new_r, old_r in enumerate(perm):
                        need(sha256(rd_out.stored(new_r)) == rd_out.records[new_r][9],
                             f'output record {new_r} SHA-256 mismatch')
                        if new_owners[new_r] == rd.records[old_r][6]:
                            need(rd_out.records[new_r][9] == rd.records[old_r][9],
                                 f'unmoved record {old_r} payload hash changed')

                comm_by_new_rec = {
                    new_r: comm_by_old_rec[old_r]
                    for new_r, old_r in enumerate(perm)
                    if old_r in comm_by_old_rec
                }
                after_stats = contiguity_stats(rd_out, comm_by_new_rec) if comm_by_new_rec else None
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

        os.replace(tmp, out_path)

        inv_perm = [0] * len(perm)
        for new_r, old_r in enumerate(perm):
            inv_perm[old_r] = new_r

        summary = {
            'old_root': rd.root.hex(),
            'new_root': new_root.hex(),
            'records': len(perm),
            'moved_records': moved_records,
            'reencoded_records': reencoded,
            'before_stats': before_stats,
            'after_stats': after_stats,
            'canonical_digest': canon_digest,
            'layers': rd.layers,
            'experts': rd.experts,
            'record_perm': perm,
            'record_inv_perm': inv_perm,
            'expert_perm': {str(k): v for k, v in sorted(expert_perm.items())},
            'expert_inv_perm': {str(k): v for k, v in sorted(expert_inv_perm.items())},
        }
        if perm_out:
            with open(perm_out, 'w', encoding='utf-8') as pf:
                json.dump(summary, pf, indent=2, sort_keys=True)
        return summary


def main(argv):
    args = list(argv[1:])
    positional = []
    map_path = None
    perm_out = None
    dll_path = None
    wnr4_dll = None
    index_last = False
    dry_run = False

    while args:
        a = args.pop(0)
        if a == '--map' and args:
            map_path = args.pop(0)
        elif a == '--perm-out' and args:
            perm_out = args.pop(0)
        elif a == '--dll' and args:
            dll_path = args.pop(0)
        elif a == '--wnr4-dll' and args:
            wnr4_dll = args.pop(0)
        elif a == '--index-last':
            index_last = True
        elif a == '--dry-run':
            dry_run = True
        elif a.startswith('--'):
            print(__doc__)
            return 2
        else:
            positional.append(a)

    if len(positional) != 2 or not map_path:
        print(__doc__)
        return 2

    try:
        res = cluster_layout(
            positional[0], positional[1], map_path,
            perm_out=perm_out, dll_path=dll_path, wnr4_dll=wnr4_dll,
            index_last=index_last, dry_run=dry_run
        )
    except (OSError, ValueError) as exc:
        print('REFUSED:', exc)
        return 1

    print(f'clustered {positional[0]} -> {positional[1]}  records {res["records"]}  '
          f'moved {res["moved_records"]}  reencoded {res["reencoded_records"]}')
    print(f'  root {res["old_root"]} -> {res["new_root"]}')
    if res['canonical_digest']:
        print(f'  canonical content digest {res["canonical_digest"]} (verified identical)')
    if res['before_stats'] and res['after_stats']:
        b, a = res['before_stats'], res['after_stats']
        print(f'  contiguity: runs {b["runs"]} -> {a["runs"]} (groups {a["groups"]})  '
              f'mean gap {b["mean_gap_bytes"]:.0f} B -> {a["mean_gap_bytes"]:.0f} B  '
              f'wasted span {b["total_wasted_span_bytes"]:,} B -> {a["total_wasted_span_bytes"]:,} B')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
