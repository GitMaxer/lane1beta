# Reproduction commands

Pin sources with `python prepare_sources.py --download` (explicit) and
`python prepare_sources.py`. Use Python 3.12 with NumPy 2.3.5; for component
tests Torch 2.16.0+cpu and the project dependencies. Node for authored role
fixture. No private native assets, no GPU, no write to main.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
BASE=$PWD
export PYTHONPATH=$BASE/chart:$BASE/source/frontier:$BASE/source/zano/experiments/relational_fiber:$BASE/source/main/experiments/multidimensional_knowledge/fabric:$BASE/source/main/experiments/multidimensional_knowledge/fabric/integrated
python -m unittest discover -s core -p 'test_*.py' -v
python core/experiment_core.py --out core/reproduced.json
# chart handoff writes experiment outputs; use a scratch copy if preserving receipts
python core/experiment_chart_bridge.py
# RFC13 actual source pin for optional atlas bridge, not substituted in first tests
PYTHONPATH=$BASE/source/frontier:$BASE/source/zano13/experiments/relational_fiber:$BASE/source/main/experiments/multidimensional_knowledge/fabric:$BASE/source/main/experiments/multidimensional_knowledge/fabric/integrated python core/experiment_atlas_bridge.py
(cd chart && python -m unittest -v test_scoped_charts)
(cd index && python -m unittest -v test_experiment)
node role/verify_role.js
python native_bridge/native_role_bridge.py --selftest
python native_bridge/test_role_handoff.py
PYTHONPATH=$BASE/source/main:$BASE/ca3 python -m pytest -q ca3/test_component_probe.py
PYTHONPATH=$BASE/source/main:$BASE/ca3 python ca3/component_probe.py --out ca3/reproduced.json
PYTHONPATH=$BASE/core:$BASE/ca3:$BASE/source/frontier:$BASE/source/zano/experiments/relational_fiber:$BASE/source/main/experiments/multidimensional_knowledge/fabric:$BASE/source/main/experiments/multidimensional_knowledge/fabric/integrated:$BASE/source/main python ca3/fiber_native_probe.py --out ca3/reproduced_fiber.json
python native_bridge/native_role_bridge_component.py --repo "$BASE/source/main" --verify-only
python native_bridge/native_role_bridge_component.py --repo "$BASE/source/main"
```

The native readout component prints a raw compressed base64 transport to
stdout; use the delivered captured evidence rather than treating its summary
as a trained owner checkpoint. The full raw archive includes
`audit_results.py`, which independently reconstructs actual aggregate
measurements from capture files. Large benchmark tests are not ordinary CI,
and rerun timing is not expected to match the original.
