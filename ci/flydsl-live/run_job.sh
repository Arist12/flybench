#!/bin/bash
# Run one live-kernel job (FlyDSL version x kernel x shape) in a detached container on one local card.
# usage: run_job.sh <version> <tag> <commit> <kernel-adapter> <spec.json> <aiter-mode 0|main> <renderD> <outdir> <workdir>
set -uo pipefail
V=$1; TAG=$2; COMMIT=$3; KERNEL=$4; SPEC=$5; AITER=$6; RENDER=$7; OUT=$8; WORK=$9; FIX=${10:-}
IMG="flydsl-ci:$V"
SID=$(basename "$SPEC" .json)
NAME="fbci-${V//./_}-${KERNEL//[._]/_}-${SID//[._]/_}"
mkdir -p "$OUT/harness"
cp -a "$WORK/harness/." "$OUT/harness/"
cp "$SPEC" "$OUT/spec.json"
docker rm -f "$NAME" >/dev/null 2>&1
AITER_ARG=""
if [ "$AITER" != "0" ]; then AITER_ARG="--aiter-main"; fi
FIX_ARG=""
if [ -n "$FIX" ]; then FIX_ARG="--fix $FIX"; fi
docker run -d --name "$NAME" --network none --ipc private --shm-size 32g --security-opt no-new-privileges \
  --device /dev/kfd --device "$RENDER" \
  --group-add "$(stat -c %g /dev/kfd)" --group-add "$(stat -c %g "$RENDER")" \
  -v "$OUT:/out" -w /out \
  -e FLYBENCH_FLYDSL_VERSION="$V" -e FLYBENCH_FLYDSL_COMMIT="$COMMIT" \
  "$IMG" /bin/sh -c '
    /opt/venv/bin/python /out/harness/setup_tree.py --src /opt/flybench/flydsl-'"$TAG"' --dst /out/tree '"$AITER_ARG"' '"$FIX_ARG"' --manifest /out/tree_manifest.json > /out/setup.log 2>&1 || { echo 3 > /out/exit; exit 3; }
    chmod -R a+rX /out/tree /out/harness
    PYTHONPATH=/out/harness:/out/tree PYTHONUNBUFFERED=1 /opt/venv/bin/python -u /out/harness/run_live.py \
      --kernel '"$KERNEL"' --spec /out/spec.json --src /opt/flybench/src --tree /out/tree --out /out \
      --version '"$V"' --commit '"$COMMIT"' > /out/run.log 2>&1
    echo $? > /out/exit
  '
rc=$?
echo "$NAME rc=$rc"
