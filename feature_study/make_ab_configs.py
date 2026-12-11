"""Training configs of the feature-set A/B test: points x (74 features, sel30) x depth (2, 3) x scheduler (cosine, plateau).

Starts from the round1 L3_128 seed 0 configs of each sample, so only the varied keys differ.
Writes configs/ab_sel30/<variant>/<point>/training.yml and configs/ab_sel30/list.txt (condor/submit_list.sub);
results: /eos/cms/store/user/$USER/topsbi/results/reco/Run2_v6b/ab_sel30/<variant>/<point>.

usage (from the repo root): python feature_study/make_ab_configs.py [tag ...]
  tags: keys of SAMPLES; default sel30 n74. With tags, the list is configs/ab_sel30/list_<tags>.txt, so earlier lists stay.
"""
import os
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
POINTS = ['cQj31_p_y5', 'ctj8_p_y5']  # singlet (tails), octet (interference)
SAMPLES = {'sel30': 'Run2_v6b_sel30', 'n74': 'Run2_v6b', 'sel30_log': 'Run2_v6b_sel30_log'}
TAGS = sys.argv[1:] or ['sel30', 'n74']
DEPTHS = [2, 3]
SCHEDULERS = ['cosine', 'plateau']
RESULTS = f"/eos/cms/store/user/{os.environ['USER']}/topsbi/results/reco/Run2_v6b/ab_sel30"
OUT = REPO / 'configs/ab_sel30'


def network(depth, width=128, dropout=0.2):  # same layout as configs/create_configs.py
    layers = [{'type': 'Linear', 'out': width, 'activation': 'LeakyReLU'}]
    layers += [{'type': 'Linear', 'in': width, 'out': width, 'activation': 'LeakyReLU', 'dropout': dropout}
               for _ in range(depth - 1)]
    return layers + [{'type': 'Linear', 'in': width, 'out': 1, 'activation': 'Sigmoid'}]


listing = []
for tag in TAGS:
    sample = SAMPLES[tag]
    for depth in DEPTHS:
        for sched in SCHEDULERS:
            variant = f'{tag}_L{depth}_{sched}'
            for point in POINTS:
                config = yaml.safe_load(open(REPO / f'configs/round1/{sample}/L3_128/seed_0/{point}/training.yml'))
                config['network'] = network(depth)
                config['scheduler'] = sched  # plateau: factor 0.5, lr_patience 5 (defaults); warmup_epochs unused
                config['name'] = f'{RESULTS}/{variant}/{point}'
                path = OUT / variant / point / 'training.yml'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None))
                listing.append(str(path))
out_list = OUT / ('list_' + '_'.join(TAGS) + '.txt' if sys.argv[1:] else 'list.txt')
out_list.write_text('\n'.join(listing) + '\n')
print(f'{len(listing)} configs, list: {out_list}')
