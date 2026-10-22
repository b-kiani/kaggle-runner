#!/usr/bin/env bash
# usage: tools/poll.sh SLEEP_SECONDS MAX_LOOPS exp1 exp2 ...   (prints statuses; exits when all finished)
sl=$1; loops=$2; shift 2
for i in $(seq 1 $loops); do
  all=1; line="$(date +%H:%M)"
  for e in "$@"; do
    out=$(timeout 240 python3 tools/kr.py fetch "$e" 2>&1)
    st=$(echo "$out" | grep -o '"status": "[a-z]*"' | head -1 | cut -d'"' -f4)
    line="$line $e=${st:-?}"
    case "$st" in complete|error|cancel*) ;; *) all=0;; esac
  done
  echo "$line"
  [ $all = 1 ] && exit 0
  sleep "$sl"
done
