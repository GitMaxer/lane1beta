# RFC-23 — Native Causal Reachability & Threshold-Aware Semantic Actuation

RFC22 [actual component CI](https://github.com/GitMaxer/lane1beta/actions/runs/52648905350):
144 matched arms / 432 physical ticks, 144 anchors restored, 12 distinct
owners. All 32 signed input probes and 24 external references changed
exported end hashes, while measured Mesh remained identical. Differential
response rank was 0. End hashes also contain buffers and metadata; not proof
of a layer-level neuronal effect. The RFC22 operator stayed rejected.

A local linear inverse cannot learn an operator if its response Jacobian is
zero. A spiking system can have discontinuous thresholds and recurrent
dwell dependence, so the RFC23 alternative is a bounded empirical
**causal reachability atlas**: sample a fixed sparse family of signed
directions, amplitudes and durations, record the earliest detectable change
at each native measurement channel, select only independently qualified
minimum-cost programs.

* Fixed 4-dimensional orthonormal Walsh basis in the first four real afferents,
  48 programs, two off-grid evaluator-only target responses per seed.
* 4 FIT owners, 4 CAL owners, 4 HOLD owners. FIT selects a pulse program
  from observed trajectory response; later splits cannot change it.
* Compared against no intervention, exact zero repeat, same-cost sign sham
  and wrong-task direction. Equal input L2-squared cost is not equal ATP.
* Actual layer records: router input and zone weights, post-thalamic
  afferents, post-step pyramidal basal/somatic/apical voltage, adaptive
  threshold/refractory/last FF current/energy, zonal spikes, Mesh and
  winner/source category. Earliest changes are observations, not proof of
  a single causal anatomical edge. Post-step voltage is not peak voltage.
* Minimum observed positive cost at each layer is a **tested upper bound**
  on a threshold if responsive, not guaranteed exact/global threshold.
  No positive sample means unreachable *within this tested family*,
  not proof that all physical actuation is impossible.
* Detached policy + full hash-bound evidence; exact exported owner/RNG
  rollback, disjoint physical trajectories and old-probe protection.
  At most 340 matched arms / 2040 observed ticks (plus unscored warmup).
  No production hooks or weight mutations during interventions.

The A/B labels are synthetic fixture tasks defined by independent reference
pulses, not acquired linguistic source authority. Initial configuration is
an engineered disposable component (not unmodified/learned G3). This does
not prove SLL, full-organism chemistry, real semantic control or speech.
Neither positive nor negative outcome licenses runtime promotion.

[Preregistration](PREREG.md) fixes the sweep, budgets and qualification
before running any fresh native experiment. A zero-effect or rejected
candidate is a scientifically meaningful negative result, whereas
broken state integrity fails CI.

## Repeat
```bash
D=experiments/knowledge_core_unification/causal_reachability
python -m unittest discover -s "$D" -v
python "$D/test_reachability.py" --out synthetic.json
PYTHONPATH=. python "$D/native_reachability.py" --out native.json
python "$D/prior_receipt.py" /path/to/rfc22-native-component-evidence.zip
```
The prior receipt command checks the exact pinned original CI ZIP, not the
Library bundle. The native run needs PyTorch, and the synthetic run only
NumPy. GitHub Actions separates these two scopes.
