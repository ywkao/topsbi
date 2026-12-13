"""Per-feature sensitivity of a reco train.p to each of the 16 WCs (one WC at a time, the others at 0).

For every feature, the stitched weights w^s(theta) = L_era s_q(z) . T(theta) x 1000 are summed per bin once, for the
columns of T that a single WC touches (SM, linear, quadratic), so any c_i is a cheap polynomial in c_i afterwards.
Bins: the feature yaml's uniform binning (out-of-range events in the edge bins), merged until N_eff(SM) >= 30.

Metric: Asimov Pearson chi2(c) = sum_b (w_b(c) - w_b(0))^2 / w_b(0), the expected-data statistical sensitivity of the
binned feature alone (signal only, no background, no systematics: a ranking, not a limit). The MC-statistics noise
of the numerator, sum_e (w_e(c) - w_e(0))^2 per bin, is subtracted. From chi2(c) < 4 (scanned on a grid in c):
  width  = length of the 2 sigma interval of c around 0 with this feature, width_rate = the same from the total yield
           only (width_all, width_rate_all: every region with chi2 < 4, incl. the rate-only degenerate one);
  gain   = width_rate / width (>= 1; how much the shape of the feature adds to counting events).
Also the linear Fisher information I = sum_b S_i,b^2 / S_0,b (noise-subtracted) and its shape part I - I_rate.

usage: python feature_study/sensitivity.py <train.p> <features.yml> <outdir> [--year-loc 73] [--max-events N]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

WCS = 'cQd1 ctj1 cQj31 ctj8 ctd1 ctd8 ctGRe ctGIm cQj11 cQj18 ctu8 cQd8 ctu1 cQu1 cQj38 cQu8'.split()  # coefs order
LUMI = [19.52, 16.81, 41.48, 59.83]  # fb^-1, indexed by the era column
YEAR_LOC = 73  # default; --year-loc for other samples (Run2_v7: 90)
NW = len(WCS)
LIN = [(i + 1) * (i + 2) // 2 for i in range(NW)]  # T index of (i+1, 0), get_lower_tri (i, j<=i) order
QUAD = [(i + 1) * (i + 2) // 2 + i + 1 for i in range(NW)]  # T index of (i+1, i+1)
# accumulated columns: 0 SM, 1..16 linear, 17..32 quadratic, then per WC sum_e lin^2, lin*quad, quad^2, then sum_e w0^2
NCOL = 1 + 2 * NW + 3 * NW + 1


def accumulate(path, features, max_events, chunk=1_000_000):
    """Per feature, [fine bin, NCOL] sums over events (float64)."""
    tensors = torch.load(path, weights_only=False, mmap=True).tensors
    n = len(tensors[0]) if max_events is None else min(max_events, len(tensors[0]))
    fine = {k: np.linspace(f['min'], f['max'], f['nbins'] + 1) for k, f in features.items()}
    sums = {k: torch.zeros(len(e) - 1, NCOL, dtype=torch.float64) for k, e in fine.items()}
    lumi = torch.tensor(LUMI, dtype=torch.float64) * 1000
    for start in range(0, n, chunk):
        x = tensors[0][start:start + chunk].double()
        c = tensors[1][start:start + chunk].double() * lumi[x[:, YEAR_LOC].long()][:, None]
        lin, quad = c[:, LIN], c[:, QUAD]
        m = torch.cat([c[:, :1], lin, quad, lin * lin, lin * quad, quad * quad, c[:, :1] ** 2], 1)
        for k, f in features.items():
            e = torch.from_numpy(fine[k])
            b = (torch.bucketize(x[:, f['loc']].contiguous(), e, right=True) - 1).clamp(0, len(e) - 2)
            sums[k].index_add_(0, b, m)
        print(f'{min(start + chunk, n)}/{n} events', flush=True)
    return {k: s.numpy() for k, s in sums.items()}, fine


def merge(s, edges, min_neff=30):
    """Merge neighbouring bins until N_eff(SM) >= min_neff, as tools.metrics.merge_sparse_bins but on bin sums."""
    groups, cur = [], []
    for i in range(len(s)):
        cur.append(i)
        sw, sw2 = s[cur, 0].sum(), s[cur, -1].sum()
        if sw2 > 0 and sw**2 / sw2 >= min_neff:
            groups.append(cur)
            cur = []
    if cur:  # remainder folded into the last complete bin
        groups[-1:] = [groups[-1] + cur] if groups else [cur]
    return np.array([s[g].sum(0) for g in groups]), np.array([edges[g[0]] for g in groups] + [edges[-1]])


def chi2(s, i, c):
    """Noise-subtracted Asimov chi2 for WC i at values c [n_c], from merged sums s [bins, NCOL] -> [n_c]."""
    c = c[:, None]
    w0, sl, sq = s[:, 0], s[:, 1 + i], s[:, 1 + NW + i]
    ll, lq, qq = s[:, 1 + 2 * NW + i], s[:, 1 + 3 * NW + i], s[:, 1 + 4 * NW + i]
    d = c * sl + c**2 * sq
    v = c**2 * ll + 2 * c**3 * lq + c**4 * qq
    return ((d**2 - v) / w0).sum(1)


def width(chi, grid):
    """Length of {c: chi2(c) < 4} on the grid: (the interval around c = 0, all of it).

    All of it can include a second, disjoint region where the total yield returns to the SM (rate-only degeneracy);
    every feature with any shape lifts that, so the ranking uses the interval around 0.
    """
    inside = chi < 4
    out = np.flatnonzero(~inside)
    zero = len(grid) // 2
    lo, hi = out[out < zero].max(initial=0), out[out > zero].min(initial=len(grid) - 1)
    return grid[hi] - grid[lo], np.diff(grid)[inside[:-1] & inside[1:]].sum()


ap = argparse.ArgumentParser()
ap.add_argument('data')
ap.add_argument('features')
ap.add_argument('outdir')
ap.add_argument('--year-loc', type=int, default=YEAR_LOC, help='era column (Run2_v6b 73, Run2_v7 90)')
ap.add_argument('--max-events', type=int, help='first N events, for a quick test only: train.p is ordered (m_tt slices)')
args = ap.parse_args()
YEAR_LOC = args.year_loc
out = Path(args.outdir)
out.mkdir(parents=True, exist_ok=True)
features = {k: f for k, f in yaml.safe_load(open(args.features)).items() if f['loc'] != YEAR_LOC}

cache = out / 'bin_sums.npz'
if cache.exists():
    z = np.load(cache)
    fine_sums = {k: z[f's_{k}'] for k in features}
    fine = {k: z[f'e_{k}'] for k in features}
else:
    fine_sums, fine = accumulate(args.data, features, args.max_events)
    np.savez(cache, **{f's_{k}': v for k, v in fine_sums.items()}, **{f'e_{k}': v for k, v in fine.items()})
merged = {k: merge(fine_sums[k], fine[k]) for k in features}

# SM distribution of every feature, from the fine bin sums (out-of-range events sit in the edge bins)
sd = out / 'sm'
sd.mkdir(exist_ok=True)
for k, f in features.items():
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.stairs(fine_sums[k][:, 0], fine[k])
    ax.set_xlabel(f['label'] + (f" [{f['unit']}]" if 'unit' in f else ''))
    ax.set_ylabel('expected events (Run 2, SM)')
    ax.set_title(k)
    fig.tight_layout()
    fig.savefig(sd / f'{k}.png', dpi=90)
    plt.close(fig)
total = next(iter(merged.values()))[0].sum(0, keepdims=True)  # one bin: rate only

rows, scans = [], {}
for i, wc in enumerate(WCS):
    cmax = 1e-3
    while chi2(total, i, np.array([-cmax, cmax])).min() < 25:  # grid well past the rate-only 2 sigma points
        cmax *= 2
    half = cmax * np.logspace(-5, 0, 3000)
    grid = np.concatenate([-half[::-1], [0], half])
    chi_rate = chi2(total, i, grid)
    w_rate, w_rate_all = width(chi_rate, grid)
    out_rate = grid[chi_rate >= 4]
    scans[wc] = (out_rate[out_rate < 0].max(initial=-cmax), out_rate[out_rate > 0].min(initial=cmax))  # rate 2 sigma
    I_rate = (total[0, 1 + i] ** 2 - total[0, 1 + 2 * NW + i]) / total[0, 0]
    for k, (s, e) in merged.items():
        I = ((s[:, 1 + i] ** 2 - s[:, 1 + 2 * NW + i]) / s[:, 0]).sum()
        w, w_all = width(chi2(s, i, grid), grid)
        rows.append(dict(feature=k, wc=wc, nbins=len(s), width=w, width_rate=w_rate, gain=w_rate / w,
                         width_all=w_all, width_rate_all=w_rate_all, I_lin=I, I_lin_shape=I - I_rate))

with open(out / 'sensitivity.csv', 'w') as f:
    f.write(','.join(rows[0]) + '\n')
    for r in rows:
        f.write(','.join(f'{v:.6g}' if isinstance(v, float) else str(v) for v in r.values()) + '\n')

names = list(features)
gain = np.array([[r['gain'] for r in rows if r['wc'] == wc] for wc in WCS]).T  # [features, wcs]
shape = np.array([[r['I_lin_shape'] for r in rows if r['wc'] == wc] for wc in WCS]).T

# heatmap 1: gain of every feature, yaml order
fig, ax = plt.subplots(figsize=(9, 0.22 * len(names) + 1.5))
im = ax.imshow(gain, aspect='auto', cmap='viridis')
ax.set_xticks(range(NW), WCS, rotation=90)
ax.set_yticks(range(len(names)), names, fontsize=7)
fig.colorbar(im, label='width(rate only) / width(feature), 2$\\sigma$ interval of $c_i$')
ax.set_title('reco feature sensitivity per WC (others at 0)')
fig.tight_layout()
fig.savefig(out / 'heatmap_gain.png', dpi=110)
plt.close(fig)

# heatmap 2: linear shape Fisher information, normalized to the best feature of each WC
norm = np.clip(shape, 0, None) / np.clip(shape, 0, None).max(0, keepdims=True)
fig, ax = plt.subplots(figsize=(9, 0.22 * len(names) + 1.5))
im = ax.imshow(norm, aspect='auto', cmap='YlOrRd', vmin=0, vmax=1)
ax.set_xticks(range(NW), WCS, rotation=90)
ax.set_yticks(range(len(names)), names, fontsize=7)
fig.colorbar(im, label='$I_{\\rm shape}$ (linear, around SM) / max over features')
ax.set_title('linear shape Fisher information per WC')
fig.tight_layout()
fig.savefig(out / 'heatmap_linear_shape_fisher.png', dpi=110)
plt.close(fig)

# heatmap 3: top-10 per WC, rank x WC with the feature name in the cell (like ttbar_ml/validation)
top = np.argsort(-gain, 0)[:10]
fig, ax = plt.subplots(figsize=(16, 6))
ax.imshow(np.take_along_axis(gain, top, 0), aspect='auto', cmap='viridis')
for r in range(10):
    for j in range(NW):
        ax.text(j, r, f'{names[top[r, j]]}\n{gain[top[r, j], j]:.2f}', ha='center', va='center', fontsize=6, color='w')
ax.set_xticks(range(NW), WCS, rotation=90)
ax.set_yticks(range(10), range(1, 11))
ax.set_ylabel('rank')
ax.set_title('top 10 features per WC (cell: feature, gain)')
fig.tight_layout()
fig.savefig(out / 'heatmap_top10.png', dpi=110)
plt.close(fig)

lines = ['| WC | rate-only 2σ interval | ' + ' | '.join(f'#{r + 1}' for r in range(10)) + ' |', '|' + '---|' * 12]
for j, wc in enumerate(WCS):
    lo, hi = scans[wc]
    lines.append(f'| {wc} | [{lo:.3g}, {hi:.3g}] | ' + ' | '.join(f'{names[top[r, j]]} ({gain[top[r, j], j]:.2f})'
                                                               for r in range(10)) + ' |')
(out / 'top10.md').write_text('\n'.join(lines) + '\n')

# overlays: top 6 features of each WC at the rate-only 2 sigma points, from the merged bin sums
od = out / 'overlays'
od.mkdir(exist_ok=True)
for j, wc in enumerate(WCS):
    fig, axes = plt.subplots(2, 6, figsize=(24, 6), sharex='col', gridspec_kw={'height_ratios': [3, 1]})
    for col, f in enumerate(top[:6, j]):
        s, e = merged[names[f]]
        ax, rax = axes[0, col], axes[1, col]
        for c, ls in [(0.0, '-'), *[(v, '--') for v in scans[wc]]]:
            h = s[:, 0] + c * s[:, 1 + j] + c**2 * s[:, 1 + NW + j]
            ax.stairs(h, e, ls=ls, label='SM' if c == 0 else f'{wc}={c:.3g} (yield x{h.sum() / s[:, 0].sum():.3f})')
            rax.stairs(h / s[:, 0], e, ls=ls, baseline=None)
        ax.set_yscale('log')
        ax.set_title(f'{names[f]}  gain {gain[f, j]:.2f}', fontsize=9)
        ax.legend(fontsize=6)
        rax.axhline(1, color='gray', lw=0.5)
        rax.set_xlabel(features[names[f]]['label'])
    axes[0, 0].set_ylabel('expected events (Run 2)')
    axes[1, 0].set_ylabel('/ SM')
    fig.suptitle(f'{wc}: top 6 features, at the rate-only 2$\\sigma$ points')
    fig.tight_layout()
    fig.savefig(od / f'{wc}.png', dpi=90)
    plt.close(fig)
print(f'wrote {out}')
