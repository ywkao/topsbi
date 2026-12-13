# condor: full workflow

Sample → roots → training configs → training (GPU) → validation (CPU).

- Submit from `~/topsbi-condor` (AFS): the schedd does not accept an EOS submit directory.
- Jobs read the repo (`code=`) when they start: do not edit it while jobs are queued or running.
- Logs: `~/topsbi-condor/logs/`.

## setup (once)

```sh
R=<topsbi checkout>            # e.g. /eos/home-y/$USER/SWAN_projects/analysis/topsbi-wt/reco
mkdir -p ~/topsbi-condor/logs
cp $R/condor/{run.sh,submit_list.sub,retry_failed.sh,prep_sample.sh,prep_sample.sub,run_validation.sh,submit_validation.sub} ~/topsbi-condor/
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$R/src:$PYTHONPATH
```

Names used below:

```sh
SN=Run2_v7_sel35_log           # sample name in configs/create_configs.py
TAG=L2_128_nodrop              # name of this ensemble (--tag)
RES=/eos/cms/store/user/$USER/topsbi/results/reco/$SN/round1/$TAG
```

## 1. roots, zero terms, cross points (once per sample)

The sample is described by `local/samples/<sample>.yml` (data path, era column, lumi, output file names).

```sh
cd ~/topsbi-condor
condor_submit code=$R sample=local/samples/Run2_v7.yml prep_sample.sub
```

Writes `local/{roots,zero_terms,cross_points}_reco_Run2_v7.yml`. The WC points are the roots of
σ(θ)/σ_SM = 1 + y for each WC with y = 2.5, 5, 10 % (`--yields` in `local/find_roots.py`), and the cross points
at y = 5 % (`--level` in `local/find_cross_points.py`).

A new sample also needs an entry in `SAMPLES` in `configs/create_configs.py` (see `Run2_v7_sel35_log` there).

## 2. training configs

```sh
cd $R
python3 configs/create_configs.py --sample $SN --tag $TAG --seeds 0 1 \
  --depth 2 --width 128 --dropout 0 --batch 50000 --lr 1e-3 --scheduler plateau --patience 40 --reference generation
```

Writes `configs/round1/$SN/$TAG/seed_<s>/<point>/training.yml`, one `list.txt` per seed, and
`validation_seeds_0_1.yml`. `-h` lists every option.

## 3. training

```sh
cd ~/topsbi-condor
cat $R/configs/round1/$SN/$TAG/seed_{0,1}/list.txt > list_${SN}_${TAG}.txt
condor_submit code=$R configlist=list_${SN}_${TAG}.txt submit_list.sub
```

One GPU job per config. Check:

```sh
condor_q
ls $RES/seed_*/*/complete/performance.yml | wc -l        # done when it equals the number of configs
grep -l -i "Traceback" ~/topsbi-condor/logs/*.err
```

After the queue is empty, resubmit only the configs without a result:

```sh
for s in 0 1; do
  ./retry_failed.sh $R/configs/round1/$SN/$TAG/seed_$s/list.txt     # writes retry_seed_<s>.txt
  condor_submit code=$R configlist=retry_seed_$s.txt submit_list.sub
done
```

## 4. validation

```sh
cd ~/topsbi-condor
condor_submit code=$R config=$R/configs/round1/$SN/$TAG/validation_seeds_0_1.yml extra=--refit submit_validation.sub
```

`--refit` builds the ensemble cache (`$RES/validation_seeds_0_1/ensemble/`): needed on the first run and after any
network was retrained. To rerun on an existing cache, use `extra=`. Outputs: `ensemble_diagnostics.yml`,
`proposed_points.yml`, `plots/` in `$RES/validation_seeds_0_1/`.

## plots on the web (optional)

```sh
cd $R
W=/eos/user/${USER:0:1}/$USER/www/topsbi/reco/round1_${SN}_$TAG
condor/to_www.sh /eos/cms/store/user/$USER/topsbi/results/reco/$SN/round1 $W
for p in group_closure.png r_closure.png r_spread.png; do python3 make_compare.py $W --plot $p --group; done
```
