#!/bin/bash
set -e
cd "$(dirname "$0")/.."
export PYTHONPATH="/tmp/lane-chronology-4aa429:$PWD/lane-web-r2-deps:$PWD/lane-web-r2-minideps:$PWD/lane-web-codec-deps:$PWD/overnight-wave14-context-owner:$PWD/overnight-wave13-source-address:$PWD/overnight-wave12-ca3-competition:$PWD/overnight-wave09-structural-ingress"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python overnight-wave14-context-owner/context_live.py --assets "$PWD/lane-web-r2-assets" --dir "$PWD/overnight-wave14-context-owner" --seeds "$@"
