#!/usr/bin/env bash
# A new run goes into its own directory. Never modify the published lock.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs
export MNIST_PREVIOUS="${MNIST_PREVIOUS:-$(realpath ../algorithm_intelligence/mnist_expression)}"
PYTHON="${PYTHON:-$(realpath -s ../.venv/bin/python)}"
work=$(mktemp -d "$PWD/runs/replay.XXXXXXXX")
echo "Training in $work"
cp -- *.py *.hpp *.cpp PROTOCOL.md protocol.sha256 "$work/"
cd "$work"
mkdir -p runs results models
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
stage() {
    local name=$1
    shift
    "$PYTHON" meter.py "$name" "$PYTHON" -u "$@"
}
stage screen screen.py
stage quad quadratic.py pilot
stage pairs pairs.py pilot
stage sparse sparse.py pilot
OPENBLAS_NUM_THREADS=1 stage geometry geometry.py
stage tilt tilt.py
stage refine refine.py
OPENBLAS_NUM_THREADS=1 stage compress compress.py
stage refit refit.py
stage netpilot nets.py pilot
stage tune tune.py
stage hybrid hybrid.py
stage repeat1 repeats.py 1 mlp128 tiny12
stage repeatCNN repeats.py 3 cnn
stage repeat2 repeats.py 2 feat96 stride16
stage repeat3 repeats.py 2 stride14
stage tiny10 match.py
stage repeat10 repeats.py 2 tiny10
stage quantnet quantnet.py
stage augment augment.py
stage export export.py
stage val native.py
stage choose choose.py
stage freeze freeze.py
echo "Frozen independent run at $work. Use evaluate.py there for final scoring."
