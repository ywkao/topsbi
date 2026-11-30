# configs for the reco trainings

`create_configs.py` writes every training config of the round-1 EFT ensemble, the condor lists and the validation config.
Run it from the repo root, after:

```sh
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PWD/src:$PYTHONPATH
python configs/create_configs.py --sample 2017_v4_hl19 --seeds 0 1 \
    [--depth 3] [--width 128] [--lr 0.001] [--dropout 0.2] [--tag L3_128] [--results <dir>]
```

Defaults: L3 x 128, dropout 0.2, lr 1e-3, tag (output folder name) `L3_128`. Give a new `--tag` when changing the
architecture, otherwise the configs of the default folder are overwritten.

- Output: `configs/round1/<sample>/<tag>/`: `zero_terms.yml`, `seed_<s>/<point>/training.yml` (one directory per network: validation names the networks by it), `seed_<s>/list.txt` (condor),
  `validation_seeds_<s1>_<s2>.yml`.
- Results: `/eos/cms/store/user/$USER/topsbi/results/reco/<sample>/round1/<tag>/seed_<s>/<point>` (or `--results`).
- Points per seed: 152. 1D: 16 WCs x (+c_p, -c_p) x 2.5 / 5 / 10% yield (96). Cross: one point per kept pair, each
  WC at its 5% root, on the diagonal with the highest n_eff/N (56). c0 = SM, so no SM network. 89 kept terms.

## samples

Everything about a sample is in `SAMPLES` at the top of `create_configs.py`: data directory, features yml, era column
(`year_loc`), njets column, lumi, the 1D roots, the cross points and the zero terms. A new sample (e.g. full Run 2) is
a new entry.

| sample | inputs |
|---|---|
| `2017_v4` | all 61 features (42 low level + 19 high level) + era |
| `2017_v4_hl19` | the 19 high-level features + era (same events; copy made with a local extract script) |

The network takes every feature column of `train.p`; the features yml only names them for plots and closure. So a
feature set is a sample: a copy of the data with only those columns.
The roots, cross points and zero terms are computed on the sample's `train.p`, with weights including the era
luminosity, as in training.

Notes on 2017_v4: `train.p` is ordered by m_tt slice (`ids[:, 2]`), so never look at its first N events only
(training shuffles, so it is not affected).

How to submit and validate: `condor/README.md`.
