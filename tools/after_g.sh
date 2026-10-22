#!/usr/bin/env bash
# Wait for a stage-G kernel to finish, then push the dataset's per-seed stage-C kernels (CPU).
# usage: tools/after_g.sh DATASET SUFFIX SEEDS...   e.g.  tools/after_g.sh ciciot2023 "" 0 1 2 3 4
ds=$1; sfx=$2; shift 2
g="g-${ds}${sfx}"
for i in $(seq 1 200); do
  st=$(timeout 240 python3 tools/kr.py fetch "$g" 2>&1 | grep -o '"status": "[a-z]*"' | head -1 | cut -d'"' -f4)
  echo "$(date +%H:%M) $g=$st"
  case "$st" in complete) break;; error|cancel*) echo "stage G failed"; exit 1;; esac
  sleep 300
done
cs=()
for s in "$@"; do cs+=("c-${ds}${sfx}-s${s}"); done
tools/push_queue.sh 300 100 "${cs[@]}"
