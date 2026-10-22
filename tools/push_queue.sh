#!/usr/bin/env bash
# Push experiments in order, retrying while Kaggle's concurrent batch-GPU limit (2) is reached.
# usage: tools/push_queue.sh SLEEP_SECONDS MAX_TRIES exp1 exp2 ...
sl=$1; tries=$2; shift 2
for e in "$@"; do
  for i in $(seq 1 $tries); do
    out=$(timeout 280 python3 tools/kr.py push "$e" 2>&1)
    if echo "$out" | grep -q "successfully pushed"; then echo "$(date +%H:%M) pushed $e"; break; fi
    if echo "$out" | grep -q "Maximum batch GPU session count"; then sleep "$sl"; continue; fi
    echo "$(date +%H:%M) push $e failed: $(echo "$out" | tail -3 | tr '\n' ' ')"; break
  done
done
