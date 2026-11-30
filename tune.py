"""Optuna hyper-parameter sweep for topsbi.train (upstream main returns the config; the loss is read from
<name>/complete/performance.yml).

usage: python tune.py <base_config.yml> [--trials N] [--study NAME] [--storage sqlite:///optuna.db]

The base yml fixes data, training point, features, scheduler, epochs; this script overrides network, learningRate
(batchSize stays at the base value). Upstream train.py has Adam only and no weight decay, so those are not tuned.
"""
import argparse
import copy
import os

import optuna
import yaml

from topsbi.train import main


def build_network(n_layers, n_nodes, dropout):
    """n_layers hidden Linear(n_nodes) layers, dropout on all but the first, Sigmoid output (no dropout on it)."""
    layers = [{'type': 'Linear', 'out': n_nodes, 'activation': 'LeakyReLU'}]
    layers += [{'type': 'Linear', 'in': n_nodes, 'out': n_nodes, 'activation': 'LeakyReLU', 'dropout': dropout}
               for _ in range(n_layers - 1)]
    return layers + [{'type': 'Linear', 'in': n_nodes, 'out': 1, 'activation': 'Sigmoid'}]


def objective(trial, base, outdir):
    cfg = copy.deepcopy(base)
    cfg['network'] = build_network(
        trial.suggest_int('n_layers', 2, 5),
        trial.suggest_categorical('n_nodes', [64, 128, 256, 512]),
        trial.suggest_float('dropout', 0.0, 0.3),
    )
    cfg['learningRate'] = trial.suggest_float('learningRate', 1e-4, 1e-2, log=True)
    cfg['name'] = os.path.join(outdir, f'trial_{trial.number:04d}')
    main(cfg)
    with open(os.path.join(cfg['name'], 'complete', 'performance.yml')) as f:
        perf = yaml.safe_load(f)
    trial.set_user_attr('auc', perf['auc'])
    trial.set_user_attr('best_epoch', perf['best_epoch'])
    return perf['best_test_loss']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('config', help='base yml config (fixed knobs live here)')
    ap.add_argument('--trials', type=int, default=30)
    ap.add_argument('--study', default='topsbi')
    ap.add_argument('--storage', default=None, help='e.g. sqlite:///optuna.db (resume); keep it off EOS')
    args = ap.parse_args()

    with open(args.config) as f:
        base = yaml.safe_load(f)
    outdir = os.path.join(base['name'], 'optuna')
    os.makedirs(outdir, exist_ok=True)

    def save(study, _trial):
        """After every trial: the table and the best trial, so a killed job keeps what it finished."""
        study.trials_dataframe().to_csv(os.path.join(outdir, 'trials.csv'), index=False)
        done = [t for t in study.trials if t.value is not None]
        if done:
            best = min(done, key=lambda t: t.value)
            with open(os.path.join(outdir, 'best.yml'), 'w') as f:
                yaml.safe_dump({'number': best.number, 'value': best.value, 'params': best.params,
                                'auc': best.user_attrs.get('auc')}, f)

    study = optuna.create_study(
        direction='minimize',
        study_name=args.study,
        storage=args.storage,
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=base.get('seed', 42)),
    )
    study.optimize(lambda t: objective(t, base, outdir), n_trials=args.trials, callbacks=[save])
    print(open(os.path.join(outdir, 'best.yml')).read())
