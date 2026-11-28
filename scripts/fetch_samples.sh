#!/bin/sh
# Download the non-convex test meshes used by tests/run_tests.py
# (optional: the tests skip them when absent).
set -e
cd "$(dirname "$0")/.."
mkdir -p samples/downloaded
for f in spot cow; do
  curl -sfL -o samples/downloaded/$f.obj \
    https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/$f.obj
done
echo "Meshes downloaded to samples/downloaded"
