#!/bin/bash
# usage: run.sh <code dir (repo or worktree)> <config.yml>
set -e
echo "[run.sh] host=$(hostname) code=$1 config=$2"
nvidia-smi -L || true
source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh
export PYTHONPATH=$1/src:$PYTHONPATH
cd $1 && git log --oneline -1
python3 -m topsbi.train "$2"
