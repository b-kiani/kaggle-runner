#!/usr/bin/env bash
# Push experiments in order, retrying while Kaggle's concurrent batch-GPU limit (2) is reached.
# usage: tools/push_queue.sh SLEEP_SECONDS MAX_TRIES exp1 exp2 ...
# Success/failure is read from the push receipt in the results branch (.results/results/<exp>/push.json).
sl=$1; tries=$2; shift 2
for e in "$@"; do
  for i in $(seq 1 $tries); do
    timeout 280 python3 tools/kr.py push "$e" >/dev/null 2>&1
    (cd .results && git pull -q >/dev/null 2>&1)
    r=.results/results/$e/push.json
    if [ -f "$r" ] && python3 -c "import json,sys; sys.exit(0 if json.load(open('$r')).get('ok') else 1)"; then
      echo "$(date +%H:%M) pushed $e"; break
    fi
    if [ -f "$r" ] && grep -q "Maximum batch GPU session count" "$r"; then sleep "$sl"; continue; fi
    echo "$(date +%H:%M) push $e failed: $(python3 -c "import json; print(json.load(open('$r')).get('cli_output','?')[:300])" 2>/dev/null)"
    break
  done
done
