"""Optimizer study at c0 = generation point, sel30_log L2 plateau: batch size x learning rate x init seed.

Starts from configs/ab_gen/sel30_log_L2_plateau_gen/<point> and changes only batchSize, learningRate, patience
(40 for all), seed (network init, dropout, batch order) and name; the test split is fixed by split_seed (the split of
the ab_gen runs, seed 0), so every job early-stops on the same events and seeds compare pairwise. The plateau
scheduler keeps factor 0.5 and lr_patience 5 (written out explicitly).
Writes configs/ab_opt/<variant>/seed_<s>/<point>/training.yml and configs/ab_opt/list.txt (condor/submit_list.sub),
which lists only the networks without a result yet (no complete/performance.yml);
results: /eos/cms/store/user/$USER/topsbi/results/reco/Run2_v6b/ab_opt/<variant>/seed_<s>/<point>.

usage (from the repo root): python feature_study/make_ab_opt_configs.py
"""
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
BASE = REPO / 'configs/ab_gen/sel30_log_L2_plateau_gen'
POINTS = ['cQj31_p_y5', 'ctj8_p_y5', 'SM']
BATCHES = {'b10k': 10_000, 'b50k': 50_000}
LRS = {'lr1e-3': 1e-3, 'lr3e-4': 3e-4}
SEEDS = [1, 2, 3]
SPLIT_SEED = 0
RESULTS = f"/eos/cms/store/user/{os.environ['USER']}/topsbi/results/reco/Run2_v6b/ab_opt"
OUT = REPO / 'configs/ab_opt'

listing = []
for b, batch in BATCHES.items():
    for l, lr in LRS.items():
        for seed in SEEDS:
            for point in POINTS:
                config = yaml.safe_load(open(BASE / point / 'training.yml'))
                assert config['batchSize'] == 10_000 and config['learningRate'] == 1e-3 and config['seed'] == 0
                tail = f'{b}_{l}/seed_{seed}/{point}'
                config.update(
                    batchSize=batch,
                    learningRate=lr,
                    patience=40,
                    factor=0.5,
                    lr_patience=5,
                    seed=seed,
                    split_seed=SPLIT_SEED,
                    name=f'{RESULTS}/{tail}',
                )
                path = OUT / tail / 'training.yml'
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None))
                if not Path(config['name'], 'complete/performance.yml').exists():
                    listing.append(str(path))
(OUT / 'list.txt').write_text('\n'.join(listing) + '\n')
n = len(BATCHES) * len(LRS) * len(SEEDS) * len(POINTS)
print(f'{n} configs, {len(listing)} without a result in list: {OUT / "list.txt"}')
