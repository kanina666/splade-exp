#!/bin/bash
# Build the patched SEISMIC (with search_adaptive) from third_party/seismic/seismic_patched.tar.gz and compare it with
# plain SEISMIC on MS MARCO 200k.
# Usage (from the repository root):  nohup bash experiments/negative/adaptive_seismic/build_and_run_adaptive.sh > adaptive.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
DATA=${DATA:-/data/$USER}
ENC=${ENC:-$DATA/msmarco_200000_enc}
PY311=$DATA/env311/bin/python
export RUSTUP_HOME=$DATA/rustup CARGO_HOME=$DATA/cargo   # Rust on /data, not in the home directory
export PIP_CACHE_DIR=$DATA/pipcache

echo "=== 1. Rust (nightly, required by the vectorium dependency) ==="
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
  curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain nightly --no-modify-path || exit 1
fi
source "$CARGO_HOME/env"
rustc --version

echo "=== 2. Building the wheel ==="
rm -rf seismic_patched wheels_patched
tar xzf third_party/seismic/seismic_patched.tar.gz
$PY311 -m pip install -q maturin || exit 1
build() { (cd seismic_patched && RUSTUP_TOOLCHAIN=$1 $DATA/env311/bin/maturin build --release -i $PY311 -o ../wheels_patched); }
if ! build nightly; then
  echo "latest nightly failed, trying nightly-2026-10-15 (close to the package release date)"
  rustup toolchain install nightly-2026-10-15 --profile minimal && build nightly-2026-10-15 || exit 1
fi

echo "=== 3. Installing into env311 (replaces plain pyseismic-lsr; the original search is unchanged) ==="
$PY311 -m pip install --force-reinstall --no-deps wheels_patched/*.whl || exit 1
$PY311 -c "import seismic; assert hasattr(seismic.SeismicIndex, 'search_adaptive'); print('search_adaptive ok')" || exit 1

echo "=== 4. Measurements ==="
for NP in 1000 2000; do
  echo "######## n_postings=$NP ########"
  $PY311 experiments/negative/adaptive_seismic/seismic_adaptive_eval.py --docs "$ENC/docs.npz" --queries "$ENC/queries.npz" --n-postings $NP \
    --out "$DATA/adapt_$NP.npz" --build-threads 8 | tee adaptive_np$NP.txt
done
echo "done: adaptive_np*.txt"
