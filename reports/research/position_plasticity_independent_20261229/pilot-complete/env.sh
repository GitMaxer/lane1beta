# Run from the isolated workspace containing source/, prior/, deps/ and independent_protocol/.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/source:$ROOT/deps:$ROOT/prior/wave-16-trajectory-credit:$ROOT/prior/wave-15-role-transport:$ROOT/prior/wave-14-context-owner:$ROOT/prior/wave-13-source-address:$ROOT/prior/wave-12-ca3-competition:$ROOT/prior/wave-09-structural-ingress"
for path in wave-17-response-span wave-18-epistemic wave-19-role-witness wave-20-role-credit wave-21-role-lane wave-22-plasticity-localization wave-23-chem-role-gain wave-24-encoder-protection wave-25-position-gate; do
  export PYTHONPATH="$ROOT/prior/$path:$PYTHONPATH"
done
export PYTHONPATH="$ROOT/independent_protocol:$PYTHONPATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
