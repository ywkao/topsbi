"""A/B test of the reference point: c0 = generation point instead of the SM, L2 / L3 x plateau / cosine, n74 and sel30_log.

Starts from the round1 L3_128 seed 0 configs (c0 = SM) and changes c0, network, scheduler and name; adds the SM
network (c1 = SM), which is learned when c0 is not the SM. Compare with configs/ab_sel30/<tag>_L2_plateau (c0 = SM).
Writes configs/ab_gen/<variant>/<point>/training.yml and configs/ab_gen/list.txt (condor/submit_list.sub), which
lists only the networks without a result yet (no complete/performance.yml), so a resubmit never overwrites one;
results: /eos/cms/store/user/$USER/topsbi/results/reco/Run2_v6b/ab_gen/<variant>/<point>.

usage (from the repo root): python feature_study/make_ab_gen_configs.py
"""
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
POINTS = ['cQj31_p_y5', 'ctj8_p_y5', 'SM']
SAMPLES = {'n74': 'Run2_v6b', 'sel30_log': 'Run2_v6b_sel30_log'}
RESULTS = f"/eos/cms/store/user/{os.environ['USER']}/topsbi/results/reco/Run2_v6b/ab_gen"
OUT = REPO / 'configs/ab_gen'
DEPTHS = [2, 3]
SCHEDULERS = ['plateau', 'cosine']
WIDTH, DROPOUT = 128, 0.2


def network(depth):  # same layout as configs/create_configs.py
    layers = [{'type': 'Linear', 'out': WIDTH, 'activation': 'LeakyReLU'}]
    layers += [{'type': 'Linear', 'in': WIDTH, 'out': WIDTH, 'activation': 'LeakyReLU', 'dropout': DROPOUT}
               for _ in range(depth - 1)]
    return layers + [{'type': 'Linear', 'in': WIDTH, 'out': 1, 'activation': 'Sigmoid'}]


listing = []
variants = [(tag, sample, depth, sched) for tag, sample in SAMPLES.items() for depth in DEPTHS for sched in SCHEDULERS]
for tag, sample, depth, sched in variants:
    variant = f'{tag}_L{depth}_{sched}_gen'
    for point in POINTS:
        base = 'cQj31_p_y5' if point == 'SM' else point
        config = yaml.safe_load(open(REPO / f'configs/round1/{sample}/L3_128/seed_0/{base}/training.yml'))
        wcs = config['wcs']
        sm = [1.0] + [0.0] * len(wcs)
        assert config['c0'] == sm
        config['c0'] = [1.0] + [-0.5 if wc in ('ctGRe', 'ctGIm') else 1.5 for wc in wcs]  # generation point
        if point == 'SM':
            config['c1'] = sm
        config['network'] = network(depth)
        config['scheduler'] = sched  # plateau: factor 0.5, lr_patience 5 (defaults); cosine: warmup_epochs 5
        config['name'] = f'{RESULTS}/{variant}/{point}'
        path = OUT / variant / point / 'training.yml'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None))
        if not Path(config['name'], 'complete/performance.yml').exists():
            listing.append(str(path))
(OUT / 'list.txt').write_text('\n'.join(listing) + '\n')
print(f'{len(variants) * len(POINTS)} configs, {len(listing)} without a result in list: {OUT / "list.txt"}')
