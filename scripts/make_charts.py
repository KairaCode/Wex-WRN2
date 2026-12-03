# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Ludovico Zanichelli
"""The PNG charts of the README, in assets/charts/ (one light and one dark file each).

    python scripts/make_charts.py [OUT_DIR]      (not -I when matplotlib is in the user site)

Needs matplotlib. The measured numbers are copied from the pages named in each chart's footnote (docs/BENCHMARKS.md
sections); the test counts are read from wex4/vectors/MANIFEST.tsv and the CI workflow files when the script runs.
Change a number here only together with its source page."""
import collections
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import chartstyle as cs  # noqa: E402

GB = 1e9


# Routed-expert bytes of the published safetensors, summed from their headers by scripts/expert_bytes.py:
# patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-MXFP4 @ 4ab649b2 (7,680 experts in 40 layers; the 384 MTP experts
# have other names and are not counted) and amd/Qwen3.8-Flash-Next-Quark-MXFP4 @ b71e28af (24,576 experts).
V41_ORIGINAL, Q38_ORIGINAL = 144_388_915_200, 64_172_851_200
# Whole built WEX4 + WNR4 containers (2026-11-21 to 2026-12-03, docs/BENCHMARKS.md):
# GLM-5.3-Flash-Uncensored 321B-A15B WNR4-I4 (12,384 records, research/e2e-wnr4-20261203),
# DeepSeek V4.1 REAP-192 WNR4-MX (7,680 records), Qwen3.8 MXFP4 WNR4-MX G=32 pb=5 required=0x4 (24,576 records,
# research/e2e-wnr4-20261203), Qwen3.8 INT4-g64 WNR4-I4 (24,576 records: G=4 production & G=32 archive,
# research/wnr4-i4-20261122), and Qwen3.8 UD-IQ1_M WNR4-GG (24,576 records, research/wnr4-gg-20261121).
GLM53_DECODED, GLM53_WNR4_I4 = 175_305_129_984, 146_603_069_440
V41_WNR4, Q38_WNR4 = 122_872_295_424, 56_326_574_080
Q38_I4_RAW, Q38_WNR4_I4_G4, Q38_WNR4_I4_G32 = 67_995_492_352, 53_961_261_056, 53_294_047_232
Q38_GG_RAW, Q38_WNR4_GG = 34_862_370_816, 33_377_181_696


def chart_sizes(t):
    # docs/BENCHMARKS.md: "DeepSeek V4.1 REAP-192: container sizes", "Qwen3.8-Flash-Next MXFP4",
    # "WNR4 record codec: container sizes, ratio and decode speed", and "2026-12-03" (GLM-5.3 321B WNR4-I4).
    glm53 = [('raw INT4-g64 experts', GLM53_DECODED, 'muted', '181.4 GB safetensors shards'),
             ('WNR4-I4 (codec 8)', GLM53_WNR4_I4, 'aqua', '0.836 of raw · −34.8 GB vs shards')]
    v41 = [('original MXFP4 files', V41_ORIGINAL, 'muted', 'published safetensors'),
           ('raw WEX1', 144_389_472_256, 'gray', '+557,056 B header and table'),
           ('WNR2', 129_905_360_896, 'orange', None), ('WNR3-CZ', 123_306_192_896, 'blue', None),
           ('WNR4-MX', V41_WNR4, 'aqua', None)]
    q38 = [('original MXFP4 files', Q38_ORIGINAL, 'muted', 'published safetensors'),
           ('raw WEX4', 64_251_047_936, 'gray', '+78.2 MB index and 4 KiB alignment'),
           ('WNR3', 56_532_672_512, 'blue', None), ('WNR4-MX (G=32 v2)', Q38_WNR4, 'aqua', None)]
    q38i4 = [('raw int4-g64', Q38_I4_RAW, 'muted', 'uncompressed WEX4 RAW'),
             ('WNR4-I4 (G=4 prod)', Q38_WNR4_I4_G4, 'aqua', '0.794 of original · 0.027 ms GPU'),
             ('WNR4-I4 (G=32 archive)', Q38_WNR4_I4_G32, 'aqua', None)]
    q38gg = [('raw GGUF 2-bit', Q38_GG_RAW, 'muted', 'experts-only WEX4 RAW'),
             ('WNR4-GG', Q38_WNR4_GG, 'aqua', None)]
    h = 9.75
    fig = cs.figure(t, h)
    cs.header(fig, t, 'Same experts, fewer bytes',
              'Routed-expert bytes: as published on Hugging Face, then in the containers. Every record decodes back\n'
              'to the published bytes (WNR3-CZ / V4.1 WNR4-MX: to the same values; -0 becomes +0).', h)
    ax0 = cs.axes(fig, t, [0.26, 0.775, 0.68, 0.072], 'GLM-5.3-Flash-Uncensored 321B-A15B INT4-g64 · 12,384 experts')
    ax1 = cs.axes(fig, t, [0.26, 0.560, 0.68, 0.155], 'DeepSeek V4.1 REAP-192 MXFP4 · 7,680 experts')
    ax2 = cs.axes(fig, t, [0.26, 0.375, 0.68, 0.125], 'Qwen3.8-Flash-Next MXFP4 · 24,576 experts')
    ax3 = cs.axes(fig, t, [0.26, 0.220, 0.68, 0.098], 'Qwen3.8-Flash-Next INT4-g64 · 24,576 experts')
    ax4 = cs.axes(fig, t, [0.26, 0.095, 0.68, 0.068], 'Qwen3.8-Flash-Next UD-IQ1_M (2-bit GGUF) · 24,576 experts')
    for ax, rows in ((ax0, glm53), (ax1, v41), (ax2, q38), (ax3, q38i4), (ax4, q38gg)):
        orig = rows[0][1]
        cs.hbars(ax, [r[0] for r in rows], [r[1] / GB for r in rows], [t[r[2]] for r in rows], t, 295,
                 lambda v: f'{v:.1f} GB',
                 notes=[r[3] or f'{r[1] / orig:.3f} of original' for r in rows])
        ax.set_xticks(range(0, 201, 50))
    for ax in (ax0, ax1, ax2, ax3):
        ax.set_xticklabels([])
    ax4.set_xticklabels([f'{x} GB' for x in range(0, 201, 50)])
    cs.footer(fig, t, 'Original: safetensors expert tensors (scripts/expert_bytes.py) and GLM-5.3 321B decoded INT4-g64 records.\n'
              'Containers: docs/BENCHMARKS.md, research/e2e-wnr4-20261203, research/libwex-wnr4-20261202,\n'
              'research/wnr4-i4-20261122 and research/wnr4-gg-20261121. GB = 10^9 bytes.', h)
    return fig


def chart_codecs(t):
    # docs/BENCHMARKS.md, "WNR3 against general-purpose codecs on real expert records (2026-11-15, 24 experts)";
    # DeepSeek V4.1 WNR4 ratio (0.8488 on 2,048 held-out records): research/wnr4-20261121/README.md;
    # Qwen3.8 INT4-g64 WNR4-I4 (0.78333) vs zstd 19 (0.8074) on 256 held-out records: research/wnr4-i4-20261122.
    h = 7.9
    fig = cs.figure(t, h)
    cs.header(fig, t, 'WNR3 and WNR4 save more than general-purpose compressors',
              'Real expert records per checkpoint: their bytes as published, then stored by each codec '
              '(shorter is better).', h)
    v41_rec = 18_800_640
    q3_rec = 10_027_008
    mm_rec = 7_520_256
    i4_total = 256 * 2_764_800   # 256 held-out int4-g64 records (2,764,800 B each)
    panels = [
        (f'DeepSeek V4.1 Flash · 8 records of {v41_rec:,} B',
         [('original MXFP4 files', 8 * v41_rec, 'muted'),
          ('WNR4-MX', 8 * v41_rec * 0.8488, 'aqua'),
          ('WNR3', 8 * v41_rec * 0.8796, 'blue'),
          ('brotli', 8 * v41_rec * 0.9222, 'gray'),
          ('zstd 19', 8 * v41_rec * 0.9268, 'gray'),
          ('zlib 9', 8 * v41_rec * 0.9297, 'gray'),
          ('lzma 9e', 8 * v41_rec * 0.9306, 'gray'),
          ('lz4hc 12', 8 * v41_rec * 0.9557, 'gray')]),
        (f'Qwen3-235B MXFP4 · 8 records of {q3_rec:,} B',
         [('original MXFP4 files', 8 * q3_rec, 'muted'),
          ('WNR3', 8 * q3_rec * 0.8919, 'blue'),
          ('brotli', 8 * q3_rec * 0.8951, 'gray'),
          ('zstd 19', 8 * q3_rec * 0.8966, 'gray'),
          ('zlib 9', 8 * q3_rec * 0.8999, 'gray'),
          ('lzma 9e', 8 * q3_rec * 0.9043, 'gray'),
          ('lz4hc 12', 8 * q3_rec * 0.9527, 'gray')]),
        (f'MiniMax-M2.1 MXFP4 · 8 records of {mm_rec:,} B',
         [('original MXFP4 files', 8 * mm_rec, 'muted'),
          ('WNR3', 8 * mm_rec * 0.8856, 'blue'),
          ('brotli', 8 * mm_rec * 0.9043, 'gray'),
          ('zstd 19', 8 * mm_rec * 0.9055, 'gray'),
          ('zlib 9', 8 * mm_rec * 0.9083, 'gray'),
          ('lzma 9e', 8 * mm_rec * 0.9117, 'gray'),
          ('lz4hc 12', 8 * mm_rec * 0.9556, 'gray')]),
        ('Qwen3.8-Flash-Next INT4-g64 · 256 held-out records',
         [('original int4-g64', i4_total, 'muted'),
          ('WNR4-I4', i4_total * 0.78333, 'aqua'),
          ('zstd 19', i4_total * 0.8074, 'gray')]),
    ]
    cs.size_panels(fig, t, panels, 1.25, h, row_in=0.16, gap_in=0.45)
    cs.footer(fig, t, 'Sources: docs/BENCHMARKS.md (2026-11-15, WNR3 byte-exact vs general codecs), '
              'research/wnr4-20261121 (V4.1 WNR4-MX G=128, CZ),\nand research/wnr4-i4-20261122 (Qwen3.8 INT4-g64 '
              'WNR4-I4 byte-exact vs zstd 19). Ratios do not depend on the machine.', h)
    return fig


def chart_wnr4_decode(t):
    # docs/BENCHMARKS.md, "WNR4 record codec: container sizes, ratio and decode speed":
    # RTX 5090 (CUDA 13.4, sm_120), records resident in VRAM, kernel only.
    # Real Qwen3.8 MX v2 G=32 (366.5 GB/s, 0.085 ms): research/libwex-wnr4-20261202/results.json;
    # Real I4 v2 & synth V4.1 MX / NV v2: research/wnr4-gpu-rerun-20261127;
    # v1 MX/NV (real records) and WNR3 ref: research/wnr4-20261121; GG (real records): research/wnr4-gg-20261121.
    q38_v2 = load_libwex_wnr4()['qwen38_wnr4_mx_g32_v2']['gpu_real_64_records']
    peak = [
        ('WNR4-MX v2 · Qwen3.8 (G=32, real)', q38_v2['kernel_b64_gbs'], 'aqua'),
        ('WNR4-MX v2 · V4.1 (G=32, synth)', 364.8, 'orange'),
        ('WNR4-I4 v2 · Qwen3.8 (G=32, real)', 347.0, 'aqua'),
        ('WNR4-I4 v2 · Qwen3.8 (G=4, real)', 339.9, 'aqua'),
        ('WNR4-NV v2 · Qwen3.8 (G=32, synth)', 263.9, 'orange'),
        ('WNR4-MX v1 · Qwen3.8 (real)', 209.0, 'blue'),
        ('WNR4-MX v1 · V4.1 (real)', 188.0, 'blue'),
        ('WNR4-NV v1 · Qwen3.8 (real)', 149.0, 'blue'),
        ('WNR4-GG · Qwen3.8 whole (real)', 133.0, 'aqua'),
        ('WNR3 · V4.1 (ref, real)', 105.0, 'gray'),
        ('WNR3 · Qwen3.8 (ref, real)', 91.0, 'gray'),
    ]
    h = 6.35
    fig = cs.figure(t, h)
    cs.header(fig, t, 'WNR4 GPU decode: throughput and single-record latency',
              '32-lane warp-parallel rANS on RTX 5090 (CUDA 13.4, sm_120, kernel only, records in VRAM).\n'
              'PCIe 5 end-to-end: 60.9–64.0 GB/s (MX v2 real, tracked); 61–66 GB/s (synth); multi-arch verified sm_61/86/120.', h)
    ax1 = cs.axes(fig, t, [0.305, 0.17, 0.275, 0.56], 'Peak kernel decode (GB/s)')
    cs.hbars(ax1, [r[0] for r in peak], [r[1] for r in peak], [t[r[2]] for r in peak], t, 465,
             lambda v: f'{v:.0f}' if v == int(v) else f'{v:.1f}', height=0.58)
    ax1.tick_params(axis='y', labelsize=7.7)
    ax1.set_xticks([0, 100, 200, 300, 400])
    ax1.set_xticklabels(['0', '100', '200', '300', '400'])

    ax2 = cs.axes(fig, t, [0.655, 0.17, 0.295, 0.56], '1-record latency vs G (ms)')
    ax2.grid(axis='y', color=t['grid'], linewidth=0.8)
    ax2.grid(axis='x', color=t['grid'], linewidth=0.5, linestyle=':')
    series = [
        ('I4 v2 (real)', [4, 8, 16, 32, 64], [0.027, 0.046, 0.079, 0.146, 0.290], t['aqua'], 's', '-'),
        ('MX v2 (real G=32 / synth)', [32, 128], [q38_v2['kernel_b1_ms'], 0.316], t['orange'], 'o', '--'),
        ('NV v2 (synth)', [32, 128], [0.140, 0.517], t['orange'], '^', ':'),
        ('MX v1 (real)', [32, 64, 128, 256], [0.19, 0.37, 0.75, 1.44], t['blue'], 'o', '-'),
        ('NV v1 (real)', [32, 64, 128, 256], [0.25, 0.47, 0.90, 1.79], t['blue'], '^', '--'),
        ('GG (real)', [32, 128], [0.234, 0.872], t['gray'], 'D', '-'),
    ]
    for name, gs, ms, col, mk, ls in series:
        ax2.plot(gs, ms, marker=mk, linestyle=ls, linewidth=1.9, markersize=4.6, color=col, label=name, zorder=4)
    ax2.annotate('0.027 ms\n(I4 G=4)', xy=(4, 0.027), xytext=(4.8, 0.46),
                 fontsize=7.5, fontweight='bold', color=t['aqua'],
                 arrowprops={'arrowstyle': '->', 'color': t['aqua'], 'lw': 1.1, 'shrinkA': 2, 'shrinkB': 4})
    ax2.annotate('0.085 ms\n(MX v2 real)', xy=(32, q38_v2['kernel_b1_ms']), xytext=(68, 0.05),
                 fontsize=7.0, fontweight='bold', color=t['orange'],
                 arrowprops={'arrowstyle': '->', 'color': t['orange'], 'lw': 1.0, 'shrinkA': 2, 'shrinkB': 4})
    ax2.set_xscale('log', base=2)
    ax2.set_xticks([4, 8, 16, 32, 64, 128, 256])
    ax2.set_xticklabels(['4', '8', '16', '32', '64', '128', '256'])
    ax2.set_xlim(3, 320)
    ax2.set_ylim(0, 2.0)
    ax2.set_yticks([0, 0.5, 1.0, 1.5, 2.0])
    ax2.set_yticklabels(['0', '0.5', '1.0', '1.5', '2.0 ms'])
    ax2.set_xlabel('tile group size G (cells/lane)', fontsize=8, color=t['muted'], labelpad=4)
    ax2.tick_params(axis='y', labelsize=8.2, labelcolor=t['muted'], pad=4)
    leg = ax2.legend(loc='upper left', frameon=True, facecolor=t['surface'], edgecolor=t['border'],
                     fontsize=7.0, handlelength=1.8, borderpad=0.45)
    for txt in leg.get_texts():
        txt.set_color(t['ink2'])
    cs.footer(fig, t, 'Sources: research/libwex-wnr4-20261202 (Qwen3.8 MX v2 real 366.5 GB/s, 0.085 ms), research/wnr4-gpu-rerun-20261127\n'
              '(I4 v2 real; V4.1 MX / NV v2 synth, orange), research/wnr4-20261121 (v1 real, WNR3), research/wnr4-gg-20261121 (GG).', h)
    return fig


MACHINE = ('Machine: RTX 5090 (32 GB VRAM), AMD Ryzen 9 7950X3D, 32 GB DDR5-6200, Windows 11; engines built with gcc '
           '16.2 and CUDA 13.4.\nDrives: U: = NVMe PCIe 4.0 (Gen4), C: = NVMe PCIe 5.0 (Gen5), a full copy of the '
           'container on each; "U: + C:" splits the expert reads 38/62.\nRAM budget: the cap the engine is given for '
           'its RAM use (15–16 GB in the V4.1 runs, 13 GB in the Qwen3.8 runs), not the 32 GB of the machine.')


def chart_speed(t):
    # V4.1: NOTE-5 (2026-11-10, RAM 16 GB: WEX1 U: 2.02, WNR2 U:+C: 2.99) and r4-r9combo.log (2026-11-13,
    # RAM 15 GB, WEX4+WNR3 U:+C: + V4_WEX_SUBREADS=4 + V4_PREWARM_BATCH=1 + V41_PREFILL_SUFFIX=1: 3.83/3.84 -> 3.84).
    # Qwen3.8 (258-token prompt, RAM 13 GB): QWEN38-MXFP4-20261111.md (FP8 4.39, WNR3 9.48, RAW U: 11.48, RAW U:+C: 12.45)
    # and rdq38dma.cmp.txt (2026-11-12, WEX4 U:+C: + QT_ARENA=1 + QT_GPU_MISS=2: mean of 18.76 / 19.24 = 19.00).
    v41 = [('raw WEX1, U: Gen4', 2.02, 'gray'),
           ('WNR2, U: Gen4 + C: Gen5', 2.99, 'blue'),
           ('WEX4+WNR3, U:+C: + sub-reads', 3.84, 'aqua')]
    q38 = [('FP8 experts, U: Gen4', 4.39, 'gray'),
           ('MXFP4 WNR3, U: Gen4', 9.48, 'blue'),
           ('MXFP4 raw, U: Gen4', 11.48, 'blue'),
           ('MXFP4 raw, U: Gen4 + C: Gen5', 12.45, 'blue'),
           ('MXFP4 WEX4, U:+C: + arena/GPU-miss', 19.00, 'aqua')]
    h = 6.3
    fig = cs.figure(t, h)
    cs.header(fig, t, 'Generation speed in the engine', 'Tokens per second while generating: dual-NVMe mirror '
              'splits, WEX4 sub-reads, and VRAM arena / GPU-miss path.', h)
    fig.text(0.045, 1 - 0.96 / h, MACHINE, fontsize=8, color=t['ink2'], va='top', linespacing=1.5)
    ax1 = cs.axes(fig, t, [0.31, 0.545, 0.63, 0.135],
                  'DeepSeek V4.1 REAP-192 · RAM budget 15–16 GB · ~960–971 experts in VRAM')
    ax2 = cs.axes(fig, t, [0.31, 0.18, 0.63, 0.24],
                  'Qwen3.8-Flash-Next · RAM budget 13 GB · 258-token prompt')
    for ax, rows, xmax in ((ax1, v41, 4.7), (ax2, q38, 23.0)):
        cs.hbars(ax, [r[0] for r in rows], [r[1] for r in rows], [t[r[2]] for r in rows], t, xmax,
                 lambda v: f'{v:.2f} tok/s')
    ax1.set_xticks([0, 1, 2, 3, 4])
    ax2.set_xticks([0, 5, 10, 15, 20])
    cs.footer(fig, t, 'Sources: docs/BENCHMARKS.md ("Machine"). V4.1: NOTE-5 (2026-11-10, 7x64 tok, bit-identical) and '
              'r4-r9combo.log (2026-11-13,\n657-tok prompt, 75 tok, ABBA mean 3.84). Qwen3.8: QWEN38-MXFP4-20261111.md '
              'and rdq38dma.cmp.txt (2026-11-12, ABBA mean 19.00).\nNot comparable across the two models (different sizes, budgets, prompts).', h)
    return fig


def ci_jobs():
    """The jobs that run on every pull request, by runner, from the workflow files."""
    names = {'ubuntu-24.04': 'Linux x86-64', 'ubuntu-24.04-arm': 'Linux arm64', 'macos-15': 'macOS arm64',
             'windows-2022': 'Windows x86-64'}
    jobs = collections.defaultdict(list)
    for f in ('ci.yml', 'fuzz.yml'):
        text = open(os.path.join(ROOT, '.github', 'workflows', f), encoding='utf-8').read().split('\njobs:\n', 1)[1]
        for m in re.finditer(r'(?m)^  ([\w-]+):\n((?:(?:    .*|\s*)\n)*)', text):
            block = m.group(2)
            if re.search(r'(?m)^    if:.*workflow_dispatch', block):
                continue
            runner = re.search(r'runs-on:\s*(\S+)', block).group(1)
            if runner.startswith('$'):   # `${{ matrix.os }}`: the job runs once on each runner of its `os:` list
                runners = re.search(r'(?m)^ +os:\s*\[([^\]]+)\]', block).group(1).split(',')
            else:
                runners = [runner]
            for r in runners:
                jobs[names.get(r.strip(), r.strip())].append(m.group(1))
    assert not any(k.startswith('$') for k in jobs), 'a runs-on expression that ci_jobs() cannot resolve'
    return jobs


def chart_tests(t):
    rows = [line.rstrip('\n').split('\t') for line in open(os.path.join(ROOT, 'wex4', 'vectors', 'MANIFEST.tsv'),
                                                            encoding='utf-8') if not line.startswith('#')]
    verdicts = collections.Counter(r[2] if r[1] == 'reject' else 'accepted' for r in rows if len(r) > 2)
    accepted = verdicts.pop('accepted')
    classes = sorted(verdicts.items(), key=lambda kv: -kv[1])
    jobs = ci_jobs()
    order = sorted(jobs, key=lambda k: -len(jobs[k]))
    h = 5.4
    fig = cs.figure(t, h)
    cs.header(fig, t, 'Tested on every change', f'{len(rows)} conformance vectors, and up to {sum(map(len, jobs.values()))} CI jobs '
              'on four platforms (path-filtered on PRs, full on main).', h)
    ax1 = cs.axes(fig, t, [0.235, 0.15, 0.27, 0.64], f'Conformance vectors ({len(rows)})')
    labels = ['accepted'] + [c.replace('WEX4_E_', 'refused: ') for c, _ in classes]
    vec_max = max(accepted, max(n for _, n in classes))
    xmax_vec = max(36, int(vec_max * 1.24))
    cs.hbars(ax1, labels, [accepted] + [n for _, n in classes], [t['aqua']] + [t['blue']] * len(classes), t, xmax_vec,
             lambda v: f'{v:.0f}', height=0.62)
    ax1.tick_params(axis='y', labelsize=8.5)
    ax1.set_xticks([0, 10, 20, 30])
    ax2 = cs.axes(fig, t, [0.69, 0.47, 0.25, 0.32], 'CI jobs (4 platforms)')
    most = len(jobs[order[0]])
    cs.hbars(ax2, order, [len(jobs[k]) for k in order], [t['blue']] * len(order), t, most * 1.2, lambda v: f'{v:.0f}',
             height=0.58)
    ax2.set_xticks(range(0, most + 1, 2 if most <= 8 else 4))
    ax2.tick_params(axis='y', labelsize=8.5)
    detail = '\n'.join(f'{k}: ' + ', '.join(sorted(jobs[k])) for k in order)
    fig.text(0.535, 0.39, detail, fontsize=7.0, color=t['ink2'], va='top', linespacing=1.6, wrap=True)
    cs.footer(fig, t, 'Source: wex4/vectors/MANIFEST.tsv (for a refused file, the first rule it breaks, as the C '
              'reader c/wex4.h reports it) and .github/workflows/ci.yml, fuzz.yml\n(jobs without a manual-run condition).', h)
    return fig


def load_disk_probe():
    """Parse research/wex-rd-20261112/m1-probe.log (c/tools/wexio_probe.py, 2026-11-12)."""
    path = os.path.join(ROOT, 'research', 'wex-rd-20261112', 'm1-probe.log')
    data = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if not parts or parts[0] == 'drives':
                continue
            drv, mib, qd, gbs, p50, p99, mean = (
                parts[0], float(parts[1]), int(parts[2]),
                float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]),
            )
            data[(drv, int(round(mib)), qd)] = dict(gbs=gbs, p50=p50, p99=p99, mean=mean)
    return data


def load_st_vs_wex():
    """Parse research/disk-latency-safetensors-20261129/results.json (same-drive U: A/B, 2026-11-29)."""
    path = os.path.join(ROOT, 'research', 'disk-latency-safetensors-20261129', 'results.json')
    raw = json.load(open(path, encoding='utf-8'))['results']
    return {(r['arm'], r['qd']): r for r in raw}


def chart_disk_latency(t):
    # research/disk-latency-safetensors-20261129/results.json (same-drive U: safetensors vs WEX4, 2026-11-29)
    # and research/wex-rd-20261112/m1-probe.log (C: Gen5, U: Gen4, C:+U: dual-NVMe mirror, 2026-11-12).
    data = load_disk_probe()
    st = load_st_vs_wex()
    qds = [1, 2, 4, 8, 16]
    drives = [('C', 'C: Gen5', t['aqua'], 'o'), ('U', 'U: Gen4', t['blue'], 's'), ('C+U', 'C:+U: mirror', t['orange'], '^')]
    h = 7.35
    fig = cs.figure(t, h)
    cs.header(fig, t, 'NVMe expert read latency: safetensors vs WEX4 and dual-NVMe',
              'Unbuffered random 4 KiB-aligned reads on real DeepSeek V4.1 REAP-192 files (no OS page cache, no engine).\n'
              'Solid = p50, dashed = p99. Same-drive A/B on U: (Gen4) + multi-drive mirror probe (C: Gen5, U: Gen4, C:+U:).', h)

    # Top-left: SAME DRIVE U: safetensors (6r / 2r) vs WEX4 RAW (1r) vs WEX4 WNR4 (1r) across QD 1..16
    ax_ab = cs.axes(fig, t, [0.085, 0.53, 0.255, 0.28], 'U: safetensors vs WEX4 (V4.1)')
    ax_ab.title.set_fontsize(9.0)
    ax_ab.grid(axis='y', color=t['grid'], linewidth=0.75)
    ax_ab.grid(axis='x', color=t['grid'], linewidth=0.45, linestyle=':')
    ab_arms = [
        ('safetensors_6r', 'safetensors (6 reads)', t['gray'], 'D', '-'),
        ('safetensors_2r', 'safetensors (2 coalesced)', t['muted'], 'v', ':'),
        ('wex4_raw_1r', 'WEX4 RAW (1 read)', t['blue'], 's', '-'),
        ('wex4_wnr4_1r', 'WEX4 WNR4 (1 read)', t['aqua'], 'o', '-'),
    ]
    for arm, label, col, mk, ls in ab_arms:
        p50s = [st[(arm, q)]['p50_ms'] for q in qds]
        p99s = [st[(arm, q)]['p99_ms'] for q in qds]
        ax_ab.plot(qds, p50s, marker=mk, linestyle=ls, linewidth=1.85, markersize=4.1, color=col, label=label, zorder=4)
        if arm in ('safetensors_6r', 'wex4_wnr4_1r'):
            ax_ab.fill_between(qds, p50s, p99s, color=col, alpha=0.08, zorder=2)
            ax_ab.plot(qds, p99s, linestyle='--', linewidth=1.05, color=col, alpha=0.8, zorder=3)
    ax_ab.set_xscale('log', base=2)
    ax_ab.set_xticks(qds)
    ax_ab.set_xticklabels([str(q) for q in qds])
    ax_ab.set_xlim(0.82, 19.5)
    ax_ab.set_ylim(0, 68.0)
    ax_ab.set_yticks([0, 20, 40, 60])
    ax_ab.set_yticklabels(['0', '20', '40', '60 ms'])
    ax_ab.tick_params(axis='y', labelsize=7.7, labelcolor=t['muted'], pad=3)
    ax_ab.tick_params(axis='x', labelsize=7.7)
    ax_ab.set_xlabel('queue depth (QD)', fontsize=7.5, color=t['muted'], labelpad=3)
    leg_ab = ax_ab.legend(loc='upper left', frameon=True, facecolor=t['surface'], edgecolor=t['border'],
                          fontsize=6.6, handlelength=1.5, borderpad=0.35)
    for txt in leg_ab.get_texts():
        txt.set_color(t['ink2'])

    # Top-middle: 2 MiB (~Qwen3.8 expert) C: vs U: vs C:+U:
    # Top-right: 16 MiB (~V4.1 expert) C: vs U: vs C:+U:
    specs = [
        (2, 'WEX4 2 MiB (~Q3.8, C/U)', [0.395, 0.53, 0.25, 0.28], 7.0, [0, 2, 4, 6]),
        (16, 'WEX4 16 MiB (~V4.1, C/U)', [0.705, 0.53, 0.25, 0.28], 88.0, [0, 20, 40, 60, 80]),
    ]
    for idx, (mib, title, rect, ymax, yticks) in enumerate(specs):
        ax = cs.axes(fig, t, rect, title)
        ax.title.set_fontsize(9.0)
        ax.grid(axis='y', color=t['grid'], linewidth=0.75)
        ax.grid(axis='x', color=t['grid'], linewidth=0.45, linestyle=':')
        for drv, label, col, mk in drives:
            p50s = [data[(drv, mib, q)]['p50'] for q in qds]
            p99s = [data[(drv, mib, q)]['p99'] for q in qds]
            ax.fill_between(qds, p50s, p99s, color=col, alpha=0.09, zorder=2)
            ax.plot(qds, p50s, marker=mk, linewidth=1.85, markersize=4.1, color=col, label=label, zorder=4)
            ax.plot(qds, p99s, linestyle='--', linewidth=1.15, color=col, alpha=0.85, zorder=3)
        ax.set_xscale('log', base=2)
        ax.set_xticks(qds)
        ax.set_xticklabels([str(q) for q in qds])
        ax.set_xlim(0.82, 19.5)
        ax.set_ylim(0, ymax)
        ax.set_yticks(yticks)
        ax.set_yticklabels([f'{y} ms' if y == yticks[-1] else str(y) for y in yticks])
        ax.tick_params(axis='y', labelsize=7.7, labelcolor=t['muted'], pad=3)
        ax.tick_params(axis='x', labelsize=7.7)
        ax.set_xlabel('queue depth (QD)', fontsize=7.5, color=t['muted'], labelpad=3)
        if idx == 0:
            leg = ax.legend(loc='upper left', frameon=True, facecolor=t['surface'], edgecolor=t['border'],
                            fontsize=6.8, handlelength=1.4, borderpad=0.35)
            for txt in leg.get_texts():
                txt.set_color(t['ink2'])
        if mib == 16:
            ax.annotate('U: p99 80.4 ms\n(queueing stall)', xy=(16, data[('U', 16, 16)]['p99']),
                        xytext=(2.6, 65.0), fontsize=7.0, fontweight='bold', color=t['blue'],
                        arrowprops={'arrowstyle': '->', 'color': t['blue'], 'lw': 1.0, 'shrinkA': 2, 'shrinkB': 4})

    # Bottom-left: effective weight throughput vs QD (GB/s) — dual-NVMe + same-drive safetensors vs WEX4
    ax_bw = cs.axes(fig, t, [0.085, 0.135, 0.375, 0.27], 'Effective weight throughput vs QD (GB/s)')
    ax_bw.title.set_fontsize(9.2)
    ax_bw.grid(axis='y', color=t['grid'], linewidth=0.75)
    ax_bw.grid(axis='x', color=t['grid'], linewidth=0.45, linestyle=':')
    ax_bw.plot(qds, [data[('C+U', 16, q)]['gbs'] for q in qds], marker='^', linewidth=1.9, markersize=4.3,
               color=t['orange'], label='C:+U: WEX4 16 MiB', zorder=4)
    ax_bw.plot(qds, [data[('C', 16, q)]['gbs'] for q in qds], marker='o', linewidth=1.8, markersize=4.1,
               color=t['blue'], linestyle='--', label='C: Gen5 WEX4 16 MiB', zorder=4)
    ax_bw.plot(qds, [st[('wex4_wnr4_1r', q)]['eff_gbs'] for q in qds], marker='o', linewidth=1.9, markersize=4.3,
               color=t['aqua'], label='U: WEX4 WNR4 (eff.)', zorder=4)
    ax_bw.plot(qds, [st[('wex4_raw_1r', q)]['eff_gbs'] for q in qds], marker='s', linewidth=1.5, markersize=3.8,
               color=t['blue'], label='U: WEX4 RAW (1 read)', zorder=3)
    ax_bw.plot(qds, [st[('safetensors_6r', q)]['eff_gbs'] for q in qds], marker='D', linewidth=1.6, markersize=3.8,
               color=t['gray'], label='U: safetensors (6 reads)', zorder=3)
    ax_bw.annotate('15.4 GB/s (C:+U:)', xy=(2, data[('C+U', 16, 2)]['gbs']), xytext=(2.8, 17.5),
                   fontsize=7.0, fontweight='bold', color=t['orange'],
                   arrowprops={'arrowstyle': '->', 'color': t['orange'], 'lw': 1.0, 'shrinkA': 2, 'shrinkB': 4})
    ax_bw.annotate('7.71 GB/s (+17%\nover U: raw)', xy=(4, st[('wex4_wnr4_1r', 4)]['eff_gbs']), xytext=(5.5, 11.4),
                   fontsize=6.8, fontweight='bold', color=t['aqua'],
                   arrowprops={'arrowstyle': '->', 'color': t['aqua'], 'lw': 1.0, 'shrinkA': 2, 'shrinkB': 4})
    ax_bw.set_xscale('log', base=2)
    ax_bw.set_xticks(qds)
    ax_bw.set_xticklabels([str(q) for q in qds])
    ax_bw.set_xlim(0.82, 19.5)
    ax_bw.set_ylim(0, 19.5)
    ax_bw.set_yticks([0, 5, 10, 15])
    ax_bw.set_yticklabels(['0', '5', '10', '15 GB/s'])
    ax_bw.tick_params(axis='y', labelsize=7.7, labelcolor=t['muted'], pad=3)
    ax_bw.tick_params(axis='x', labelsize=7.7)
    ax_bw.set_xlabel('queue depth (QD)', fontsize=7.5, color=t['muted'], labelpad=3)
    leg_bw = ax_bw.legend(loc='lower right', ncol=2, frameon=True, facecolor=t['surface'], edgecolor=t['border'],
                          fontsize=6.3, handlelength=1.4, columnspacing=0.7, borderpad=0.32)
    for txt in leg_bw.get_texts():
        txt.set_color(t['ink2'])

    # Bottom-right: QD1 p50 & p99 latency breakdown (consistent format colors + explicit format legend)
    ax_q1 = cs.axes(fig, t, [0.605, 0.135, 0.355, 0.27], 'QD1 latency: p50 (bar) & p99 (dot)')
    ax_q1.title.set_fontsize(9.2)
    q1_rows = [
        ('V4.1 · safetensors (6r, U:)', st[('safetensors_6r', 1)]['p50_ms'], st[('safetensors_6r', 1)]['p99_ms'], 'gray'),
        ('V4.1 · safetensors (2r, U:)', st[('safetensors_2r', 1)]['p50_ms'], st[('safetensors_2r', 1)]['p99_ms'], 'gray'),
        ('V4.1 · WEX4 RAW (1r, U:)', st[('wex4_raw_1r', 1)]['p50_ms'], st[('wex4_raw_1r', 1)]['p99_ms'], 'blue'),
        ('V4.1 · WEX4 WNR4 (1r, U:)', st[('wex4_wnr4_1r', 1)]['p50_ms'], st[('wex4_wnr4_1r', 1)]['p99_ms'], 'aqua'),
        ('V4.1 · WEX4 16 MiB (C:)', data[('C', 16, 1)]['p50'], data[('C', 16, 1)]['p99'], 'orange'),
        ('Q3.8 · WEX4 2 MiB (U:)', data[('U', 2, 1)]['p50'], data[('U', 2, 1)]['p99'], 'blue'),
        ('Q3.8 · WEX4 2 MiB (C:)', data[('C', 2, 1)]['p50'], data[('C', 2, 1)]['p99'], 'orange'),
    ]
    labels = [r[0] for r in q1_rows]
    p50s = [r[1] for r in q1_rows]
    p99s = [r[2] for r in q1_rows]
    cols = [t[r[3]] for r in q1_rows]
    n = len(q1_rows)
    xmax = 6.6
    ax_q1.set_xlim(0, xmax)
    ax_q1.set_ylim(n - 0.5, -0.5)
    ax_q1.set_yticks(range(n))
    ax_q1.set_yticklabels(labels)
    ax_q1.tick_params(axis='y', labelsize=7.2, pad=5)
    ax_q1.set_xticks([0, 1, 2, 3, 4, 5])
    ax_q1.set_xticklabels(['0', '1', '2', '3', '4', '5 ms'])
    ax_q1.tick_params(axis='x', labelsize=7.7)
    for i, (v50, v99, c) in enumerate(zip(p50s, p99s, cols)):
        ax_q1.barh(i, v50, height=0.52, color=c, alpha=0.88, zorder=3)
        ax_q1.plot([v50, v99], [i, i], color=c, linewidth=1.45, zorder=4)
        ax_q1.scatter([v99], [i], color=c, s=17, zorder=5)
        ax_q1.text(v99 + 0.14, i, f'{v50:.2f} / {v99:.2f} ms', va='center', ha='left',
                   fontsize=6.9, color=t['ink2'], zorder=5)
    from matplotlib.patches import Patch
    q1_handles = [
        Patch(facecolor=t['gray'], label='safetensors (U:)'),
        Patch(facecolor=t['blue'], label='WEX4 RAW (U: Gen4)'),
        Patch(facecolor=t['aqua'], label='WEX4 WNR4 (U: Gen4)'),
        Patch(facecolor=t['orange'], label='WEX4 (C: Gen5)'),
    ]
    leg_q1 = ax_q1.legend(handles=q1_handles, loc='lower right', frameon=True, facecolor=t['surface'],
                          edgecolor=t['border'], fontsize=6.2, handlelength=1.1, borderpad=0.35, labelspacing=0.25)
    for txt in leg_q1.get_texts():
        txt.set_color(t['ink2'])

    cs.footer(fig, t, 'Sources: research/disk-latency-safetensors-20261129/results.json (160 real V4.1 experts on U:, 2026-11-29) and\n'
              'research/wex-rd-20261112/m1-probe.log (C:/U:/C:+U:, 2026-11-12). Disk I/O only; WNR4 also takes ~0.11 ms GPU decode.', h)
    return fig


def load_libwex_wnr4():
    """Parse research/libwex-wnr4-20261202/results.json (2026-12-02 tracked A/B)."""
    path = os.path.join(ROOT, 'research', 'libwex-wnr4-20261202', 'results.json')
    return json.load(open(path, encoding='utf-8'))


def chart_libwex_l2(t):
    # research/libwex-wnr4-20261202/results.json: libwex Single-NVMe + Pinned L2 -> GPU direct-launch v2 A/B.
    d = load_libwex_wnr4()
    q38 = {(r['mode'], r['batch']): r for r in d['libwex_qwen38_g32_v2']}
    v41 = {(r['mode'], r['batch']): r for r in d['libwex_v41_wnr4_mx']}
    h = 5.6
    fig = cs.figure(t, h)
    cs.header(fig, t, 'libwex: single-NVMe streaming & pinned L2 GPU decode',
              'Real WNR4-MX containers on RTX 5090 (sm_120, single NVMe, persistent SHA-256 pool, v2 direct launch).\n'
              'Left: cold single-expert latency with SHA-256 verify ON (-9% to -21%). Right: hot pinned-L2 GPU throughput.', h)

    # Left panel: Cold-NVMe Ver=ON B=1 latency Before vs After (ms)
    ax1 = cs.axes(fig, t, [0.275, 0.17, 0.285, 0.56], 'Cold NVMe + SHA-256 Verify (B=1, ms)')
    cold_rows = [
        ('Qwen3.8 GPU-Dev (Before)', q38[('Cold-NVMe Ver=ON GPU-Dev', 1)]['before_ms'], 'gray'),
        ('Qwen3.8 GPU-Dev (After)', q38[('Cold-NVMe Ver=ON GPU-Dev', 1)]['after_ms'], 'aqua'),
        ('Qwen3.8 Host-Scr (Before)', q38[('Cold-NVMe Ver=ON Host-Scr', 1)]['before_ms'], 'gray'),
        ('Qwen3.8 Host-Scr (After)', q38[('Cold-NVMe Ver=ON Host-Scr', 1)]['after_ms'], 'blue'),
        ('V4.1 GPU-Dev (Before)', v41[('Cold-NVMe Ver=ON GPU-Dev', 1)]['before_ms'], 'gray'),
        ('V4.1 GPU-Dev (After)', v41[('Cold-NVMe Ver=ON GPU-Dev', 1)]['after_ms'], 'aqua'),
        ('V4.1 Host-Scr (Before)', v41[('Cold-NVMe Ver=ON Host-Scr', 1)]['before_ms'], 'gray'),
        ('V4.1 Host-Scr (After)', v41[('Cold-NVMe Ver=ON Host-Scr', 1)]['after_ms'], 'blue'),
    ]
    cs.hbars(ax1, [r[0] for r in cold_rows], [r[1] for r in cold_rows], [t[r[2]] for r in cold_rows], t, 24.5,
             lambda v: f'{v:.2f} ms', height=0.58)
    ax1.tick_params(axis='y', labelsize=7.5)
    ax1.set_xticks([0, 5, 10, 15, 20])
    ax1.set_xticklabels(['0', '5', '10', '15', '20 ms'])

    # Right panel: Hot Pinned-L2 decoded throughput (GB/s) across batch sizes
    ax2 = cs.axes(fig, t, [0.64, 0.17, 0.31, 0.56], 'Hot pinned-L2 GPU decode (GB/s)')
    ax2.grid(axis='y', color=t['grid'], linewidth=0.8)
    ax2.grid(axis='x', color=t['grid'], linewidth=0.5, linestyle=':')
    q_bs = [1, 4, 16, 32, 64]
    v_bs = [1, 8, 32]
    ax2.plot(v_bs, [v41[('Hot-L2Pin Ver=OFF GPU-Dev', b)]['after_gbs'] for b in v_bs],
             marker='s', linewidth=2.0, markersize=4.8, color=t['aqua'], label='V4.1 GPU-Dev (After)', zorder=5)
    ax2.plot(v_bs, [v41[('Hot-L2Pin Ver=OFF GPU-Dev', b)]['before_gbs'] for b in v_bs],
             marker='s', linestyle='--', linewidth=1.3, markersize=3.8, color=t['gray'], label='V4.1 GPU-Dev (Before)', zorder=3)
    ax2.plot(q_bs, [q38[('Hot-L2Pin Ver=OFF GPU-Dev', b)]['after_gbs'] for b in q_bs],
             marker='o', linewidth=2.0, markersize=4.8, color=t['blue'], label='Q3.8 GPU-Dev (After)', zorder=5)
    ax2.plot(q_bs, [q38[('Hot-L2Pin Ver=OFF GPU-Dev', b)]['before_gbs'] for b in q_bs],
             marker='o', linestyle='--', linewidth=1.3, markersize=3.8, color=t['muted'], label='Q3.8 GPU-Dev (Before)', zorder=3)
    ax2.scatter([16], [v41[('Hot-L2Pin Ver=OFF GPU-E8M0', 16)]['after_gbs']], marker='^', s=36,
                color=t['orange'], zorder=6, label='GPU-E8M0 peak')
    ax2.scatter([64], [q38[('Hot-L2Pin Ver=OFF GPU-E8M0', 64)]['after_gbs']], marker='^', s=36,
                color=t['orange'], zorder=6)
    ax2.annotate('64.0 GB/s\n(V4.1 E8M0)', xy=(16, 64.04), xytext=(2.8, 67.5),
                 fontsize=7.0, fontweight='bold', color=t['orange'],
                 arrowprops={'arrowstyle': '->', 'color': t['orange'], 'lw': 1.0, 'shrinkA': 2, 'shrinkB': 4})
    ax2.annotate('57.2 GB/s\n(21.9k exp/s)', xy=(64, 57.15), xytext=(15.5, 31.5),
                 fontsize=7.0, fontweight='bold', color=t['blue'],
                 arrowprops={'arrowstyle': '->', 'color': t['blue'], 'lw': 1.0, 'shrinkA': 2, 'shrinkB': 4})
    ax2.set_xscale('log', base=2)
    ax2.set_xticks([1, 4, 8, 16, 32, 64])
    ax2.set_xticklabels(['1', '4', '8', '16', '32', '64'])
    ax2.set_xlim(0.8, 82)
    ax2.set_ylim(0, 76)
    ax2.set_yticks([0, 20, 40, 60])
    ax2.set_yticklabels(['0', '20', '40', '60 GB/s'])
    ax2.set_xlabel('batch size (experts per fetch)', fontsize=8, color=t['muted'], labelpad=4)
    ax2.tick_params(axis='y', labelsize=8.0, labelcolor=t['muted'], pad=4)
    leg = ax2.legend(loc='lower right', frameon=True, facecolor=t['surface'], edgecolor=t['border'],
                     fontsize=6.7, handlelength=1.6, borderpad=0.38)
    for txt in leg.get_texts():
        txt.set_color(t['ink2'])
    cs.footer(fig, t, 'Source: research/libwex-wnr4-20261202/results.json (2026-12-02, RTX 5090 sm_120, single NVMe, median of 25).\n'
              'Qwen3.8: 2.29 MiB stored / 2.61 MiB decoded (G=32 v2). V4.1 REAP: 16.04 MiB stored / 18.80 MiB decoded.', h)
    return fig


def load_e2e_20261203():
    """Parse research/e2e-wnr4-20261203/results.json (2026-12-03 production containers & RTX 5090 E2E)."""
    path = os.path.join(ROOT, 'research', 'e2e-wnr4-20261203', 'results.json')
    return json.load(open(path, encoding='utf-8'))


def chart_e2e_20261203(t):
    # research/e2e-wnr4-20261203/results.json: Qwen3.8 125B-A6B (WNR4-MX v2 G=32) & GLM-5.3 321B-A15B (WNR4-I4).
    d = load_e2e_20261203()
    q_dec = {r['label']: r['tok_s'] for r in d['qwen38_e2e_rtx5090']['decode_200_tokens']}
    q_st = d['qwen38_e2e_rtx5090']['cold_startup']
    g_ab = d['containers']['glm53_flash_uncensored_wnr4_i4']['engine_ab_single_nvme_gen3']

    h = 7.45
    fig = cs.figure(t, h)
    cs.header(fig, t, 'End-to-end RTX 5090 inference with WEX4 + WNR4',
              'Production WEX4 containers on RTX 5090 (sm_120): Qwen3.8 125B-A6B (WNR4-MX v2 G=32, 200-tok serve)\n'
              'and GLM-5.3 321B-A15B single-NVMe Gen3 streaming (WNR4-I4 vs safetensors shards, bit-exact).', h)

    # Top panel: Qwen3.8 decode progression (tok/s)
    ax1 = cs.axes(fig, t, [0.355, 0.445, 0.59, 0.365],
                  'Qwen3.8 125B-A6B · WNR4-MX v2 (G=32) · decode (tok/s)')
    q_rows = [
        ('Sampled (top_p=1.0, old qsort)', q_dec['Sampled (top_p=1.0, old qsort)'], 'gray', None),
        ('Greedy + CPU MTP (baseline)', q_dec['Greedy + CPU MTP (baseline)'], 'gray', 'FP8 MTP on CPU'),
        ('Sampled (temp=0.6, top_p=0.95, CPU)', q_dec['Sampled (temp=0.6, top_p=0.95, CPU)'], 'muted', 'PCIe logits + CPU'),
        ('Sampled (GPU cand -> host draw)', q_dec['Sampled (GPU cand -> host draw)'], 'blue', '+13.8%'),
        ('Greedy (temp=0, MTP=0)', q_dec['Greedy (temp=0, MTP=0)'], 'blue', 'baseline greedy'),
        ('Sampled (in-kernel GPU RNG)', q_dec['Sampled (in-kernel GPU RNG draw)'], 'blue', '+27.5% vs CPU'),
        ('Greedy + CUDA MTP (0 MB VRAM)', q_dec['Greedy + CUDA MTP (pinned, 0 MB VRAM)'], 'aqua', 'bit-exact · 2.17 ms'),
        ('Greedy + CUDA MTP (VRAM)', q_dec['Greedy + CUDA MTP (VRAM, mask_168)'], 'aqua', 'bit-exact · 1.02 ms'),
        ('Sampled + CUDA MTP (mask_mix184)', q_dec['Sampled + CUDA MTP (pinned, 0 MB VRAM)'], 'orange', '+70.4% · lossless'),
    ]
    cs.hbars(ax1, [r[0] for r in q_rows], [r[1] for r in q_rows], [t[r[2]] for r in q_rows], t, 265,
             lambda v: f'{v:.1f} tok/s', height=0.60, notes=[r[3] for r in q_rows])
    ax1.tick_params(axis='y', labelsize=7.9)
    ax1.set_xticks([0, 40, 80, 120, 160])
    ax1.set_xticklabels(['0', '40', '80', '120', '160 tok/s'])

    # Bottom-left: Qwen3.8 cold startup (s)
    ax2 = cs.axes(fig, t, [0.225, 0.145, 0.255, 0.19], 'Qwen3.8 cold startup (s)')
    ax2.title.set_fontsize(9.3)
    st_rows = [
        ('BF16 shards\n(10.0 GB RSS)', q_st['bf16_shards_s'], 'gray', None),
        ('Gen5 int8 cache\n(5.6 GB RSS)', q_st['trunk_cache_gen5_min_s'], 'aqua', '−63%'),
        ('WEX4 warmstart\n(8,832 exp)', q_st['warmstart_8832_experts_s'], 'blue', '21.7 GiB'),
    ]
    cs.hbars(ax2, [r[0] for r in st_rows], [r[1] for r in st_rows], [t[r[2]] for r in st_rows], t, 17.5,
             lambda v: f'{v:.2f} s', height=0.56, notes=[r[3] for r in st_rows])
    ax2.tick_params(axis='y', labelsize=7.4)
    ax2.set_xticks([0, 4, 8, 12])
    ax2.set_xticklabels(['0', '4', '8', '12 s'])

    # Bottom-right: GLM-5.3 321B-A15B single-NVMe Gen3 (s, lower is better)
    ax3 = cs.axes(fig, t, [0.685, 0.145, 0.265, 0.19], 'GLM-5.3 321B · Gen3 NVMe (s)')
    ax3.title.set_fontsize(9.3)
    glm_rows = [
        ('Warmstart · safetensors', g_ab['warmstart_safetensors_s'], 'gray', None),
        ('Warmstart · WEX4 I4', g_ab['warmstart_wex4_wnr4_i4_s'], 'blue', '−14.6%'),
        ('Cold decode · safetensors', g_ab['cold_decode_safetensors_s'], 'gray', None),
        ('Cold decode · WEX4 I4', g_ab['cold_decode_wex4_wnr4_i4_s'], 'aqua', '2.07x'),
    ]
    cs.hbars(ax3, [r[0] for r in glm_rows], [r[1] for r in glm_rows], [t[r[2]] for r in glm_rows], t, 108,
             lambda v: f'{v:.1f} s', height=0.58, notes=[r[3] for r in glm_rows])
    ax3.tick_params(axis='y', labelsize=7.4)
    ax3.set_xticks([0, 25, 50, 75])
    ax3.set_xticklabels(['0', '25', '50', '75 s'])

    cs.footer(fig, t, 'Source: research/e2e-wnr4-20261203/results.json (2026-12-03, RTX 5090 sm_120, Ryzen 9 7950X3D, Windows 11).\n'
              'Engine measurements on the maintainer tree reading the production WEX4+WNR4 containers (100% lossless / bit-exact).', h)
    return fig


CHARTS = {
    'sizes': chart_sizes,
    'codecs': chart_codecs,
    'wnr4-decode': chart_wnr4_decode,
    'disk-latency': chart_disk_latency,
    'libwex-l2': chart_libwex_l2,
    'e2e-20261203': chart_e2e_20261203,
    'speed': chart_speed,
    'tests': chart_tests,
}


def main(argv):
    out = argv[1] if len(argv) > 1 else os.path.join(ROOT, 'assets', 'charts')
    cs.setup_fonts()
    for name, make in CHARTS.items():
        for theme, t in cs.THEMES.items():
            print(cs.save(make(t), out, name, theme))


if __name__ == '__main__':
    main(sys.argv)
