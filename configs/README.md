# configs for the reco trainings

`create_configs.py` writes the training configs of the EFT ensemble (152 networks per seed), the condor lists and the
validation config. Run it from the repo root:

```sh
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PWD/src:$PYTHONPATH
python configs/create_configs.py --sample Run2_v6b --seeds 2 3
```

- Sample: `Run2_v6b` (full Run 2).
- Seeds: 0 and 1 of `Run2_v6b` are already trained; use the seeds you were given.
- Options: `--depth 3 --width 128 --lr 0.001 --dropout 0.2` (defaults). Changing the architecture needs a new `--tag`
  (default `L3_128`), otherwise the configs of the default folder are overwritten.
- Output: `configs/round1/Run2_v6b/L3_128/seed_<s>/` (one `training.yml` per network, `list.txt` for condor).

Submit and check: `condor/README.md`.
