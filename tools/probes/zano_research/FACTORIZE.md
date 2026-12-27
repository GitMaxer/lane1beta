# Wave42 detached held-input Mesh factorization

Candidate source: research/zano-neurodynamics b20209e69c15dfce0377353ce412dea190b02888.
Requalified independently on Lane1beta main fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267.
No active hooks: no native source, trainer, runtime schema, G3 checkpoint, physical
clock or learning-path edits. Import explicitly for isolated CPU experiments only.

## Contract and limitations

- CPU FP32, B=1, single PyTorch thread, no autocast, inference-mode or dispatch modes,
  no telemetry, exact closed owner fields and storage identities, no custom owner,
  negative/conjugate tensor view, callback, caller-provided cache or external ledger.
  The caller supplies complete, bounded contiguous held epochs with recorded
  spike/zone-weight/ATP/ADO/load/ACh/release snapshots. This is not a procedure for
  deciding whether a live organism will remain constant.
- Every epoch boundary executes the actual native integrator. Held field preparation
  caches only the constant qualified zone activity/winner and neutral NE gain. It
  optionally captures the exact native B=1 zonal per-edge eligibility drive for
  its two possible source gates, preserving duplicate slots, signed zeros and FP32
  multiplication order. No recurrence, excitation or chemical clock is skipped:
  each dynamic logical tick recomputes recurrent scatter, competition, source and
  both native trace updates in the native operation order.
- A factorized fixed candidate is not a native witness; the next actual native
  logical tick must independently establish bitwise equality before the trace-only
  path, else fail without returning the clone. All trace recurrences execute
  individually; capture observations never change whether plasticity is performed.
- The independent oracle runs real native Full and native Always (native fixed
  witness only). Complete owner and frame bytes are compared, and only the disposable
  returned copy may enter downstream native settlement. Cache byte counts are
  retained new storage only, **not peak RSS / allocated VRAM**.
- Strong source guard pins the **entire** combined moe_cortex.py worktree byte hash
  a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8 and
  native integrate/winner/projection callable identities. It deliberately refuses
  a source change, even if unrelated. Re-pin only after separately reviewing the
  exact native admission metadata, closed field schema, chemistry scalar and FP32
  gain order, zonal scatter, max/tie/negative source semantics, recurrent scatter,
  both signed-zero-preserving trace operations, frame ownership, and all updated
  integration consumer contracts; rerun **all** commands below. This is a conservative
  compatibility pin, not authentication of an arbitrary Python environment.

## Reproduce

From repository root, one-thread CPU; small disposable fixtures only.

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_zano_factorized_dynamics.py
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.zano_research.audit_factorized_dynamics
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m tools.probes.zano_research.audit_factorized_settlement
```

Source CI run 52177268538 artifact 18001744996 SHA256
bfafae27baf900ae6ac6e97512041ccf800975f812131422486de38714161be1:
5,376 unique parity ticks, 18 timed endpoint repeats. Aggregate Full 0.836983 s,
Always 0.755822 s, factorized witness 0.359646 s (2.10x vs Always).
Wave41 predictor artifact 18002549421 SHA256
944222adcb9d60bcf6a3ae153f391b732d16a24ce8893df56e6c19aacb092c81:
predictor 1.131870 s vs Always 1.098206 s, negative 3.07% aggregate. Do not
import predictive/metabolic scheduling, analytic trace models or optimization
from the older static timing controls into this detached qualification.

Local exact-main bounded six-mode audit:
6 separate seed/geometry cases, width32/128/1024, each six held epochs;
768 unique logical frame ticks, 18 endpoint repetitions (+128 constructed
fixed point/delayed independent witness controls); all alternate frames and
owners bitwise equal to Full, initial owner unchanged. Aggregate Full
0.168684 s, Always 0.167271 s, field-only Full 0.087615 s, edge witness
0.088354 s (1.89x vs Always). Edge-table variants did not uniformly dominate
field-only; the field-only Full aggregate was slightly faster here. Cache
cap falls back to field-only, observed maximum retained edge-witness cache
163,872 bytes; not peak RSS.

Actual native Mesh → real SLL predict+local credit → actual native Mesh.learn
requalification also passes. Three paired seed/width cases (17/8,29/32,53/128),
384 unique held ticks, 3 rotating timed repetitions of Full, native Always and
factorized witness (each warmed before timing). Selective eligibility captures,
nonconstant nonzero signed credit and varying recorded DA/NMDA learning samples.
Actual normalized zonal L1 changes 0.003275/0.006737/0.014275 and recurrent
0.000318/0.000795/0.002799; exact owner, scores, decoder tensor/counter/RNG,
actual update results and credit receipts for all arms. Eventless credit zero;
wrong chemistry tick and replayed credit rejected without changing either
owner; no-capture control updates SLL but not Mesh. Factorized capture plus
settlement vs native Always 1.27x / 1.49x / 1.40x in this small harness
(not a full-organism or GPU speedup). Native receiver IDs deliberately empty:
no column/router histories fabricated, no G3 retention/generation/trainer
or physical energy claims.

Remaining issue #17: live integrated clock/chemistry ownership, recorded
actually held input prevalence, genuine column/router/learning transaction
fences and rollback, CPU/GPU agreement, and net wall/peak-RAM measurements
with real integrated captures. Do not activate any experimental path by
default or infer reduced actual physical organism ticks.


### Combined requalification

The subsequent CPU generation snapshot budget changes only private snapshot
export/lease and MoE dynamic export. AST equality against initial `fe508f8`
was verified for the entire `CorticalSynapticMesh` class, `_project_zonal_events`,
`_zonal_winner_eligibility`, `MeshPopulationPattern`, and `MeshChemicalSnapshot`.
After reviewing the diff, the full-file guard was re-pinned to
`a9cd763f37ffac5358b02b9500a2e0274910d9a7a5b98aa84eabd3a0dbad17b8`.
All 11 focused tests and both actual detached oracle commands passed again
on the combined source, independently of the original qualification.
