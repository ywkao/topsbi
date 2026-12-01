# condor

One GPU job per training config.

- Submit from AFS (`~/topsbi-condor`): the batch schedd does not accept EOS paths in the submit directory.
- Jobs read the code directory when they start: do not edit it while your jobs are queued or running.

## setup (once)

```sh
R=<topsbi checkout>
mkdir -p ~/topsbi-condor/logs
cp $R/condor/run.sh $R/condor/submit_list.sub $R/condor/retry_failed.sh ~/topsbi-condor/
```

## make the configs

```sh
cd $R
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$PWD/src:$PYTHONPATH
python configs/create_configs.py --sample Run2_v6b --seeds 2 3
```

## submit

```sh
SN=Run2_v6b; TAG=L3_128
cd ~/topsbi-condor
for s in 2 3; do
  condor_submit code=$R configlist=$R/configs/round1/$SN/$TAG/seed_$s/list.txt submit_list.sub
done
```

## check

```sh
condor_q
for s in 2 3; do
  echo "seed $s: $(ls /eos/cms/store/user/$USER/topsbi/results/reco/$SN/round1/$TAG/seed_$s/*/complete/performance.yml | wc -l) / 152"
done
grep -l -i "error\|Traceback" ~/topsbi-condor/logs/*.err
```

## resubmit the failed ones

After your jobs left the queue (`condor_q` empty), list the configs without a result and submit only those:

```sh
cd ~/topsbi-condor
for s in 2 3; do
  ./retry_failed.sh $R/configs/round1/$SN/$TAG/seed_$s/list.txt      # writes retry_seed_<s>.txt
  condor_submit code=$R configlist=retry_seed_$s.txt submit_list.sub
done
```

Results: `/eos/cms/store/user/$USER/topsbi/results/reco/Run2_v6b/round1/L3_128/seed_<s>/`. When both seeds show
152 / 152, send that path: the validation combines your seeds with the others.

## validation (your seeds only)

```sh
cd $R
python -m topsbi.validation -c configs/round1/$SN/$TAG/validation_seeds_2_3.yml
```
