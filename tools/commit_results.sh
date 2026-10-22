#!/usr/bin/env bash
# Copy a directory into the `results` branch and push it.
# usage: tools/commit_results.sh <src_dir> <dest_path_in_branch> <commit_message> [replace|keep]
#   replace: delete dest first (used for run outputs so stale files disappear)
#   keep:    merge files into dest (used for push receipts)
set -euo pipefail
src="$1"; dest="$2"; msg="$3"; mode="${4:-keep}"

git config user.name "kaggle-runner"
git config user.email "kaggle-runner@users.noreply.github.com"

for attempt in 1 2 3 4; do
  rb=$(mktemp -d)
  if git ls-remote --exit-code --heads origin results >/dev/null 2>&1; then
    git fetch -q --depth=1 origin results
    git worktree add -q "$rb" FETCH_HEAD
    git -C "$rb" checkout -q -B results
  else
    git worktree add -q --detach "$rb"
    git -C "$rb" checkout -q --orphan results
    git -C "$rb" rm -rfq . >/dev/null 2>&1 || true
    git -C "$rb" clean -fdq
  fi

  if [ "$mode" = "replace" ]; then rm -rf "${rb:?}/$dest"; fi
  mkdir -p "$rb/$dest"
  cp -r "$src"/. "$rb/$dest"/

  git -C "$rb" add -A
  if git -C "$rb" diff --cached --quiet; then
    echo "nothing to commit for $dest"; git worktree remove --force "$rb"; exit 0
  fi
  git -C "$rb" commit -q -m "$msg"
  if git -C "$rb" push -q origin results; then
    echo "pushed $dest to results branch"; git worktree remove --force "$rb"; exit 0
  fi
  echo "push raced with another job, retrying ($attempt)"
  git worktree remove --force "$rb"
  sleep $((attempt * 5))
done
echo "could not push results after retries" >&2
exit 1
