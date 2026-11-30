"""Quick look at the features of a topsbi train.p: one png per feature, SM and EFT points with the ratio to SM.

usage: python plot_features.py <train.p> <features.yml> <outdir> [--points ctGRe=0.3 cQj31=1] [--max-events N]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

from topsbi.tools.data import get_lower_tri

WCS = 'cQd1 ctj1 cQj31 ctj8 ctd1 ctd8 ctGRe ctGIm cQj11 cQj18 ctu8 cQd8 ctu1 cQu1 cQj38 cQu8'.split()  # coefs order

ap = argparse.ArgumentParser()
ap.add_argument('data')
ap.add_argument('features')
ap.add_argument('outdir')
ap.add_argument('--points', nargs='*', default=['ctGRe=0.3', 'cQj31=1'])
ap.add_argument('--max-events', type=int, default=500_000)  # random subsample: train.p can be ordered (v4: by m_tt slice)
args = ap.parse_args()
out = Path(args.outdir)
out.mkdir(parents=True, exist_ok=True)

tensors = torch.load(args.data, weights_only=False, mmap=True).tensors
keep = torch.randperm(len(tensors[0]), generator=torch.Generator().manual_seed(0))[: args.max_events].sort().values
x = tensors[0][keep].double().numpy()
coefs = tensors[1][keep].double()


def weights(**wc):
    theta = torch.zeros(len(WCS) + 1)
    theta[0] = 1
    for name, value in wc.items():
        theta[1 + WCS.index(name)] = value
    return (coefs @ get_lower_tri(theta).double()).numpy()


w = {'SM': weights()}
for p in args.points:
    name, value = p.split('=')
    w[p] = weights(**{name: float(value)})
for k, v in w.items():
    print(f'{k:12s} yield / SM {v.sum() / w["SM"].sum():.4f}')

lines = []
for name, f in yaml.safe_load(open(args.features)).items():
    v = x[:, f['loc']]
    bins = np.linspace(f['min'], f['max'], f['nbins'] + 1)
    vc = np.clip(v, bins[0], bins[-1])  # out-of-range events go into the edge bins
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(6, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1]})
    h_sm = np.histogram(vc, bins, weights=w['SM'])[0]
    for k, wk in w.items():
        h = np.histogram(vc, bins, weights=wk)[0]
        label = k if k == 'SM' else f'{k} (yield x{wk.sum() / w["SM"].sum():.3f})'
        ax.stairs(h, bins, label=label)
        rax.stairs(np.divide(h, h_sm, out=np.ones_like(h), where=h_sm > 0), bins)
    ax.set_yscale('log')
    ax.set_ylabel('weighted events (coefs, no lumi)')
    ax.legend(fontsize=8, title=f'{len(v)} events, under {np.mean(v < bins[0]):.2%}, over {np.mean(v > bins[-1]):.2%}',
              title_fontsize=8)
    rax.axhline(1, color='gray', lw=0.5)
    rax.set_ylabel('/ SM')
    rax.set_xlabel(f['label'] + (f' [{f["unit"]}]' if 'unit' in f else ''))
    fig.suptitle(f'{name} (col {f["loc"]})')
    fig.tight_layout()
    fig.savefig(out / f'{name}.png', dpi=90)
    plt.close(fig)
    lines.append(f'{name:12s} col {f["loc"]:2d}  mean {v.mean():10.4g}  q0.1% {np.quantile(v, 1e-3):10.4g}  '
                 f'q99.9% {np.quantile(v, 0.999):10.4g}  under {np.mean(v < bins[0]):.3%}  over {np.mean(v > bins[-1]):.3%}')
(out / 'summary.txt').write_text('\n'.join(lines) + '\n')
