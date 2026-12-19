"""Report figures from results/ (sweep.csv, gn_shapes.csv, model_bench.json);
figures whose input is missing are skipped.

    python bench/plot.py [--talk]      (--talk: larger text for slides)"""
import csv
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402

# Reference palette (light mode), categorical slots in fixed order.
S1, S2, S3, S4, S5 = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
INK, INK2, GRID, AXIS, BAND = '#191919', '#666666', '#e7e7e7', '#c2c2c2', '#f2f2f2'
FS = 1.0                   # font scale: 1.0 for the report, larger with --talk
TALK = False               # slides: the slide title replaces the figure title
OUT_DIR = None
PEAK_GBPS = 576            # RTX 5000 Ada datasheet memory bandwidth
L2_BYTES = 64 * 2**20      # RTX 5000 Ada L2 cache

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 11, 'axes.labelsize': 9,
                     'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.edgecolor': AXIS, 'savefig.dpi': 200, 'figure.dpi': 100})


def _path(name):
    return os.path.join(common.RESULTS, name)


def _read_csv(name):
    p = _path(name)
    if not os.path.exists(p):
        print('skip: no', name)
        return None
    with open(p) as f:
        return list(csv.DictReader(f))


def _style(ax, title=None):
    ax.grid(True, which='major', color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    if title and not TALK:
        ax.set_title(title, loc='left', color=INK, pad=10)


def _save(fig, name):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.tight_layout()
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out, facecolor='white')
    plt.close(fig)
    print('wrote', os.path.relpath(out, common.PROJECT))


def _model_range():
    rows = _read_csv('gn_shapes.csv')
    if not rows:
        return None
    sizes = [int(r['elements']) for r in rows]
    return min(sizes), max(sizes)


def _shade_model(ax, rng, y_text):
    if rng:
        ax.axvspan(*rng, color=BAND, lw=0, zorder=0)
        ax.text((rng[0] * rng[1]) ** 0.5, y_text, 'GroupNorm sizes\nin the wind model',
                ha='center', va='top', color=INK2, fontsize=8 * FS)


def _lines(ax, x, rows, series, nudges=None):
    """series: (column, label, colour, linestyle). Direct labels at the right end."""
    nudges = nudges or {}
    for col, label, color, ls in series:
        y = [float(r[col]) for r in rows]
        ax.plot(x, y, color=color, lw=2, ls=ls, marker='o', ms=4.5, mec='white', mew=1,
                label=label, zorder=3)
        ax.annotate(label, (x[-1], y[-1]), xytext=(7, nudges.get(col, 0)),
                    textcoords='offset points', va='center', fontsize=8 * FS, color=INK)


def _crossover(x, slow, fast):
    """Smallest x from which `fast` stays below `slow` for every larger size."""
    for i in range(len(x)):
        if all(f < s for f, s in zip(fast[i:], slow[i:])):
            return x[i]
    return None


def fig_sweep(rows, rng):
    x = [int(r['elements']) for r in rows]
    best_cpu = [min(float(r['cpu_gold_us']), float(r['torch_cpu_mt_us'])) for r in rows]
    fast = [float(r['fastgn_gpu_us']) for r in rows]
    torch_gpu = [float(r['torch_gpu_us']) for r in rows]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    _shade_model(ax, rng, max(float(r['cpu_gold_us']) for r in rows))
    _lines(ax, x, rows, [
        ('cpu_gold_us', 'CPU, sequential C (gold)', S1, '-'),
        ('torch_cpu_mt_us', 'CPU, PyTorch multithreaded', S2, '-'),
        ('torch_gpu_us', 'GPU, PyTorch', S3, '-'),
        ('fastgn_gpu_us', 'GPU, this project', S4, '-'),
    ], nudges={'torch_gpu_us': 5, 'fastgn_gpu_us': -5})
    for xs, label in ((_crossover(x, best_cpu, fast), 'ours < best CPU'),
                      (_crossover(x, best_cpu, torch_gpu), 'PyTorch GPU < best CPU')):
        if xs:
            ax.axvline(xs, color=INK2, lw=0.8, ls=':', zorder=1)
            if not TALK:                          # on slides the callout is slide text
                ax.text(xs * 0.92, 1.15, label, color=INK2, fontsize=7.5 * FS, rotation=90, ha='right',
                        va='bottom')
    ax.set_ylim(bottom=1)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(x[0] * 0.7, x[-1] * 40)
    ax.set_xlabel('Elements per tensor   (x = [1, 32, H, H], 8 groups, fp32; data already in place)\n'
                  'CPU multithreaded = best of 8 / 16 / 24 threads at each size (i7-13700K)')
    ax.set_ylabel('Time per GroupNorm call (µs, median)')
    _style(ax, 'GroupNorm forward time vs. data size')
    _save(fig, 'fig1_cpu_vs_gpu.png')


def fig_transfers(rows, rng):
    x = [int(r['elements']) for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    _shade_model(ax, rng, max(float(r['fastgn_gpu_pageable_us']) for r in rows))
    _lines(ax, x, rows, [
        ('torch_cpu_mt_us', 'CPU, PyTorch multithreaded', S2, '-'),
        ('fastgn_gpu_us', 'GPU (ours), data on GPU', S4, '-'),
        ('fastgn_gpu_pinned_us', 'GPU (ours) + copies, pinned', S5, '--'),
        ('fastgn_gpu_pageable_us', 'GPU (ours) + copies, pageable', S5, ':'),
    ], nudges={'fastgn_gpu_pinned_us': 6, 'torch_cpu_mt_us': -6})
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(x[0] * 0.7, x[-1] * 40)
    ax.set_xlabel('Elements per tensor   (x = [1, 32, H, H], 8 groups, fp32)')
    ax.set_ylabel('Time per GroupNorm call (µs, median)')
    _style(ax, 'Including the host-to-GPU and GPU-to-host copies')
    _save(fig, 'fig2_transfers.png')


def fig_bandwidth(rows, rng):
    x = [int(r['elements']) for r in rows]
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    top = max(float(r['fastgn_gpu_GBps']) for r in rows)
    _shade_model(ax, rng, top * 1.12)
    _lines(ax, x, rows, [
        ('torch_gpu_GBps', 'PyTorch', S3, '-'),
        ('fastgn_gpu_GBps', 'This project', S4, '-'),
    ])
    ax.axhline(PEAK_GBPS, color=INK2, lw=1, ls='--', zorder=1)
    ax.text(x[0], PEAK_GBPS * 1.02, f'DRAM peak {PEAK_GBPS} GB/s', color=INK2, fontsize=8 * FS, va='bottom')
    l2_elems = L2_BYTES / 8                       # x + y (fp32) fill the L2 cache
    ax.axvline(l2_elems, color=INK2, lw=0.8, ls=':', zorder=1)
    ax.text(l2_elems * 1.7, top * 0.78, 'x + y no longer fit\nin the 64 MB L2:\nstreamed from DRAM',
            ha='left', va='center', color=INK2, fontsize=7.5 * FS)
    ax.set_xscale('log')
    ax.set_xlim(x[0] * 0.7, x[-1] * 12)
    ax.set_ylim(0, top * 1.15)
    ax.set_ylabel('Effective bandwidth (GB/s)\n8 bytes per element ÷ device time')
    ax.set_xlabel('Elements per tensor   (x = [1, 32, H, H], fp32; same tensor timed back to back)')
    _style(ax, 'How close each GPU kernel gets to memory bandwidth')
    _save(fig, 'fig3_bandwidth.png')


def fig_model_shapes(rows):
    rows = sorted(rows, key=lambda r: int(r['elements']))
    labels = [f"{r['shape'].replace('1x', '', 1)} ×{r['calls_per_forward']}" for r in rows]
    pt = [float(r['pytorch_us']) for r in rows]
    us = [float(r['fastgn_us']) for r in rows]
    y = range(len(rows))
    h = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    ax.barh([i + h / 2 + 0.01 for i in y], pt, h - 0.02, color=S3, label='PyTorch', zorder=3)
    ax.barh([i - h / 2 - 0.01 for i in y], us, h - 0.02, color=S4, label='This project', zorder=3)
    for i in y:
        ax.text(pt[i] + 3, i + h / 2, f'{pt[i] / us[i]:.1f}× faster', va='center', fontsize=7.5 * FS,
                color=INK)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=8 * FS)
    ax.set_xlabel('Time per call (µs, fp16 input under autocast, as in the model)')
    ax.set_xlim(0, max(pt) * 1.25)
    _style(ax, 'Every GroupNorm shape in the wind U-Net (C×H×W ×calls per forward)')
    ax.grid(axis='y', visible=False)
    ax.legend(frameon=False, fontsize=8 * FS, loc='lower right', labelcolor=INK)
    _save(fig, 'fig4_model_shapes.png')


def fig_end_to_end(bench):
    configs = [('pytorch', 'PyTorch'),
               ('pytorch+graph', 'PyTorch + CUDA Graph'),
               ('fastgn', 'Our GroupNorm'),
               ('fastgn+graph', 'Our GroupNorm + Graph'),
               ('fastgn+fused+graph', '+ fused GN→FiLM→GELU'),
               ('fastgn+fused+fp16w+graph', '+ fp16 weights (all)')]
    fwd = bench['unet_call']['forward']
    smp = bench['sample']['rho=0.0']
    configs = [c for c in configs if c[0] in fwd and c[0] in smp]
    panels = [([fwd[k]['ms'] for k, _ in configs], 'One U-Net forward (ms)', '{:.2f} ms'),
              ([smp[k]['median_s'] for k, _ in configs],
               'Full forecast (s)' if TALK else 'Full forecast: 400 U-Net calls (s)', '{:.3g} s')]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 0.5 * len(configs) + 1.3), sharey=True)
    for ax, (vals, title, fmt) in zip(axes, panels):
        base = vals[0]
        if TALK:
            ax.set_title(title, loc='left', color=INK, pad=10)
        ax.barh(range(len(vals)), vals, 0.66, color=S1, zorder=3)
        for i, v in enumerate(vals):
            ax.text(v + base * 0.02, i, f'{fmt.format(v)}  ({base / v:.2f}×)', va='center',
                    fontsize=8 * FS, color=INK)
        ax.set_xlim(0, base * 1.5)
        _style(ax, title)
        ax.grid(axis='y', visible=False)
    axes[0].set_yticks(range(len(configs)))
    axes[0].set_yticklabels([c[1] for c in configs])
    axes[0].invert_yaxis()
    if not TALK:
        fig.suptitle('Wind model inference, batch 1, rho = 0 (current setting); median of interleaved runs',
                     x=0.01, ha='left', color=INK2, fontsize=8.5 * FS)
    _save(fig, 'fig5_end_to_end.png')


def main():
    global FS, OUT_DIR, TALK
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--talk', action='store_true',
                    help='larger text for slides, written to results/figures/talk/')
    a = ap.parse_args()
    FS = 1.35 if a.talk else 1.0
    TALK = a.talk
    OUT_DIR = os.path.join(common.FIGURES, 'talk') if a.talk else common.FIGURES
    plt.rcParams.update({'font.size': 9 * FS, 'axes.titlesize': 11 * FS, 'axes.labelsize': 9 * FS})
    rng = _model_range()
    rows = _read_csv('sweep.csv')
    if rows:
        fig_sweep(rows, rng)
        fig_transfers(rows, rng)
        fig_bandwidth(rows, rng)
    shapes = _read_csv('gn_shapes.csv')
    if shapes:
        fig_model_shapes(shapes)
    if os.path.exists(_path('model_bench.json')):
        with open(_path('model_bench.json')) as f:
            fig_end_to_end(json.load(f))


if __name__ == '__main__':
    main()
