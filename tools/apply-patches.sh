#!/bin/bash
# Apply the X5 engine patch series on top of upstream llama.cpp.
# usage: (from inside the llama.cpp clone, at the base commit)
#   tools/apply-patches.sh /path/to/patches [base-commit]
# The default branch name is x5-engine; the patches are applied with `git am`
# so the original commit messages and authorship are kept.
set -eu
patches="${1:?usage: apply-patches.sh <patches-dir> [base-commit]}"
base="${2:-7de1119}"
git checkout -b x5-engine "$base"
git -c user.name="x5-engine" -c user.email="x5@localhost" am "$patches"/*.patch
git log --oneline "$base"..HEAD
