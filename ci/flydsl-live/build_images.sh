#!/bin/bash
# Build one derived flybench image per FlyDSL ref on this node (docker run + commit; no buildx).
# usage: build_images.sh <versions.json> <version> [<version> ...]
# The base image is the public flybench 0.1.0 release image; it carries torch/ROCm and flybench's src tree.
# Each derived image gets: pip flydsl==<wheel>, the FlyDSL source tree at <commit> in /opt/flybench/flydsl-<version>,
# and aiter main at AITER_COMMIT in /opt/flybench/aiter-<short sha> (the aiter/ops/flydsl source under test).
set -uo pipefail
VERSIONS_JSON=$1; shift
exec 9>/tmp/fbci-build.lock; flock 9
BASE=${FLYBENCH_RELEASE_IMAGE:-ghcr.io/arist12/flybench-release@sha256:1176d17c3583c850e2fc4269fa80be1630b5c4b065bcadbedce2796e6d96db90}
AITER_REPO=${AITER_REPO:-https://github.com/ROCm/aiter}
AITER_COMMIT=${AITER_COMMIT:-b21a423442a8dbf135802b9484ae24de4bb3d833}
AITER_SHORT=$(echo "$AITER_COMMIT" | cut -c1-12)
for v in "$@"; do
  img="flydsl-ci:$v"
  if docker image inspect "$img" >/dev/null 2>&1; then echo "have $img"; continue; fi
  read -r tag commit wheel < <(python3 - "$VERSIONS_JSON" "$v" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))[sys.argv[2]]
print(d["tag"], d["commit"], d["wheel"])
PY
)
  if [ -z "${tag:-}" ] || [ -z "${commit:-}" ]; then echo "BUILD FAIL $v: unknown version"; exit 1; fi
  name="fbci-build-${v//./_}"
  docker rm -f "$name" >/dev/null 2>&1
  if docker run --name "$name" --network host "$BASE" /bin/sh -c "
      /opt/venv/bin/python -m pip install --no-deps --no-cache-dir -q --force-reinstall 'flydsl==$wheel' &&
      mkdir -p /opt/flybench/flydsl-$tag &&
      (cd /opt/flybench/flydsl-$tag && git init -q && git remote add origin https://github.com/ROCm/FlyDSL &&
       (git fetch -q --depth 1 origin $commit || git fetch -q --depth 1 origin $tag) && git checkout -q FETCH_HEAD) &&
      test \"\$(git -C /opt/flybench/flydsl-$tag rev-parse HEAD)\" = '$commit' &&
      /opt/venv/bin/python -c \"import flydsl; print(flydsl.__version__)\" &&
      mkdir -p /opt/flybench/aiter-$AITER_SHORT &&
      (cd /opt/flybench/aiter-$AITER_SHORT && git init -q && git remote add origin $AITER_REPO &&
       git fetch -q --depth 1 origin $AITER_COMMIT && git checkout -q FETCH_HEAD) &&
      test \"\$(git -C /opt/flybench/aiter-$AITER_SHORT rev-parse HEAD)\" = '$AITER_COMMIT' &&
      chmod -R a+rX /opt/flybench/flydsl-$tag /opt/flybench/aiter-$AITER_SHORT" > "/tmp/fbci-build-$v.log" 2>&1; then
    docker commit "$name" "$img" >/dev/null && echo "built $img"
  else
    echo "BUILD FAIL $v"; tail -30 "/tmp/fbci-build-$v.log"; docker rm -f "$name" >/dev/null 2>&1; exit 1
  fi
  docker rm -f "$name" >/dev/null 2>&1
done
