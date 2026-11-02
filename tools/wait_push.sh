#!/usr/bin/env bash
# usage: tools/wait_push.sh "dep1 dep2" exp1 exp2 ...  : wait until every dependency is complete, then push the experiments
deps=$1; shift
while true; do
  ok=1
  for e in $deps; do
    st=$(timeout 240 python3 tools/kr.py fetch "$e" 2>&1 | grep -o '"status": "[a-z]*"' | head -1 | cut -d'"' -f4)
    case "$st" in complete) ;; error|cancel*) echo "$(date +%H:%M) dependency $e $st"; exit 1;; *) ok=0;; esac
  done
  [ $ok = 1 ] && break
  sleep 600
done
echo "$(date +%H:%M) deps complete: $deps"
tools/push_queue.sh 300 100 "$@"
