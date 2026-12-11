
Input samples
```
/eos/cms/store/user/ykao/ttsmeft/merged/Run2_v6b/nominal/train.p
/eos/cms/store/user/ykao/ttsmeft/tensors_v6/2018/TTtoLNu2Q-1Jets-smeft_MTT-0to700/tensor_TTtoLNu2Q-1Jets-smeft_MTT-0to700-4pJet_1Mu_signal_fb0d8f6b-c381-4be3-ad3e-7ea19c6822d1.p
```

References
```
/eos/home-y/ykao/SWAN_projects/analysis/ttbar_ml/validation
```

Sensitivity of each reco feature to each WC (feature_study/sensitivity.py; Asimov chi2, gain = rate-only / feature 2 sigma width)
```
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc13-opt/setup.sh; export PYTHONPATH=$PWD/src:$PYTHONPATH
python3 feature_study/sensitivity.py <train.p> features_reco_v6.yml /eos/user/y/ykao/www/topsbi/reco/feature_sensitivity_Run2_v6b
```
~25 min for Run2_v6b train.p (11.9M events); bin sums are cached in <outdir>/bin_sums.npz, so replotting takes seconds.
