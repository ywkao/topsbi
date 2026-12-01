#!/bin/bash
# List the configs of a condor list whose training has no result yet, to resubmit only those.
# A config counts as done when <name>/complete/performance.yml exists (name: from its training.yml), so failed,
# held, removed or never-run jobs are all listed. Run it after your jobs left the queue (condor_q).
#
# usage (from ~/topsbi-condor):
#   ./retry_failed.sh $R/configs/round1/Run2_v6b/L3_128/seed_2/list.txt            # writes retry_seed_2.txt
#   condor_submit code=$R configlist=retry_seed_2.txt submit_list.sub
set -e
list=$1
[ -f "$list" ] || { echo "usage: $0 <list.txt> [output]" >&2; exit 1; }
out=${2:-retry_$(basename "$(dirname "$list")").txt}

n=0; missing=0
: > "$out"
while read -r config; do
  [ -n "$config" ] || continue
  n=$((n + 1))
  name=$(sed -n 's/^name: *//p' "$config")
  if [ ! -f "$name/complete/performance.yml" ]; then
    echo "$config" >> "$out"
    missing=$((missing + 1))
  fi
done < "$list"

echo "$((n - missing)) / $n done, $missing to resubmit -> $out"
if [ "$missing" -gt 0 ]; then
  echo "resubmit: condor_submit code=<repo> configlist=$out submit_list.sub"
fi
