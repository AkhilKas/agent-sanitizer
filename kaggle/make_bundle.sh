#!/usr/bin/env bash
# Builds the Kaggle input dataset "agent-sanitizer-bundle" from this checkout:
#   COMMIT         the commit (plus "+dirty" when there are uncommitted changes)
#   code.tar.gz    `git archive` of the tracked files, including uncommitted edits (Kaggle unpacks it to code/)
#   final/         data/final/ (train, val, test, manifest, DATACARD)
# Usage: kaggle/make_bundle.sh <kaggle-username> [out-dir]   then follow kaggle/README.md
set -euo pipefail
user="${1:?usage: make_bundle.sh <kaggle-username> [out-dir]}"
out="${2:-build/kaggle-bundle}"
root="$(git rev-parse --show-toplevel)"
cd "$root"
[ -f data/final/train.jsonl ] || { echo "data/final/ is missing: run scripts/build_dataset.py"; exit 1; }
rm -rf "$out" && mkdir -p "$out"
snap="$(git stash create)"
commit="$(git rev-parse HEAD)"
if [ -n "$snap" ]; then
  git archive --format=tar.gz -o "$out/code.tar.gz" "$snap"
  echo "$commit+dirty" > "$out/COMMIT"
else
  git archive --format=tar.gz -o "$out/code.tar.gz" HEAD
  echo "$commit" > "$out/COMMIT"
fi
cp -R data/final "$out/final"
sed "s/akhilkas/$user/" kaggle/bundle-metadata.json > "$out/dataset-metadata.json"
echo "bundle in $out ($(cat "$out/COMMIT"))"
echo "first upload:  kaggle datasets create -p $out"
echo "later updates: kaggle datasets version -p $out -m 'message'"
