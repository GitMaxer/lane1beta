# RFC-20 — Source-Qualified Position-Conditioned Semantic Operators

Research candidate for the consolidated `multidimensional` branch.
Depends on stacked RFC17/18 (#73) and RFC19 (#76); no runtime writer,
native trace, chemistry, token logits, or generation authority.

## Why now

Blue03 provides fixed noncommutative relation maps and distinct orthogonal
position tags in a 24D role compartment. Its source contracts are
valuable but specific to its known task; RFC20 asks whether positions
can be **learned from paired observations**, rather than assumed or
encoded by new copies of each action. RFC19's evidence-based routing is
complementary, not superseded; its strict shock gate remains unresolved.

For row vectors and action a at hop p:

```
x_next = x R_a S_p
S_0 = I
indexed: independently estimated S_p
power:   S_p = S^p (hypothesis, not presumed true)
```

Position zero fixes the gauge (the real Blue P0 is absorbed in R_a).
The baseline fits an orthogonal action map across all train cells, or
an independent map for each observed cell; missing cells abstain to
whole-path persistence. Fit-only equal-world weighted Procrustes,
full rank and bounded condition, then independent selection and
per-world calibration against static and persistence. Strict path
position admission and summed maximum calibration world RMS proxy
(limit .5, extrapolated hops doubled); this is NOT a confidence bound.
A power model extrapolates one position beyond calibration only if
selection and calibration were beyond fit at successively later hops.
Max path 6; unknown whole path abstains, not partial completion.

Where an operator has low-rank invariant residual, store shared basis
B and local orthogonal L-I; apply x + ((x B)(L-I))B^T. Cache p=2..5
powers in the same tiny subspace, count every extra coefficient.
Dense arbitrary position matrices do NOT get the low-rank speedup.
No global entity movement or coordinate dimensions for every cell.
The fitted maps preserve Gram/norm, do not commute in general,
and reuse the same action in different positional occurrences.

## Provenance and source qualification

`operator_position/bridge.py` uses real pinned KnowledgeCore and
WitnessFabric classes, a source-only (actor,relation,position,source)
schema, actor cue receipt, and two distinct declared witnesses per
step with exact active row, ordered UTF-8 byte spans, a digest of
document/revision/raw bytes and deterministic positional occurrence.
Same literal may recur at distinct byte spans. The minimal source
contract requires the independently registered actor cue query ID to
match the exact PathProof document; it cannot be borrowed from an
unrelated document with the same actor. Each step validates at most
64 current indexed witness IDs, requires selected witness membership in
that index, and refuses conflicting current rows or ambiguous oversized
inventories. Document/revision marker pins supplied bytes and currently
issued witnesses, not an externally authenticated latest revision;
caller must explicitly revoke superseded source witnesses.
All required rows are qualified before capture. The bridge fits only exact enrolled
observation objects; actor IDs cannot cross splits. A closed
immutable proposal expires; source epoch or direct ledger changes
quarantine past and pending dependencies. A harmful terminal vetoes
future candidates, not the current prediction, until a fresh scope.
No answer lookup; no native authority. Witness groups and measurement
ticks are caller declarations, not authenticated physics or BPE
token alignment. Python scope is a trusted internal API, not a
sandbox against arbitrary same-process mutation. The observation-only
checkpoint must be replayed with an independently pinned digest;
never restores live authority. History cap requires new scope.

## Evidence (local CPU)

Source arrays: Blue03 projected-3013/3041/3067 (1024x24) and exact
octonion/position6, pinned SHA256 in position_audit.py. These are
archived native projections, but *paired labels and path endpoints
are constructed applications of known transforms*, NOT native
observed trajectories. Exact Blue fixed transform is an oracle
with zero error, not a learned baseline or a claim that RFC20
outperforms Blue. Closed-law tests measure recoverability and
generalization for that law, not language, unseen real-world facts,
or unrestricted source generalization.

After the engineering correction documented in RFC20_PREREGISTRATION:
- Blue indexed: 3/3 accepted, all 216 paths (72 per seed) covered,
  held path MSE 1.27e-15 to 1.30e-15; static path MSE ~1.8.
  10 unseen action-position cells per seed; 5184 selected
  coefficients vs 8064 for observed independent cells (35.7% fewer),
  vs 2304 static (125% MORE); 3456 vs 2016 multiply proxy/path
  compared to static (71.4% MORE), but static cannot recover law.
- Low-rank structured power: 3/3 accepted, all 216 held paths,
  p5 unseen even in selection/calibration, MSE 3.88e-30 to 8.53e-30.
  276 coefficients instead of 388–456 static (28.9–39.5% fewer);
  600 vs 635–720.17 multiplies/path/vector (5.5–16.7% fewer).
  Count compact basis, generator, all cached local matrices.
- Both: max Gram error <7e-15; prefix equality, order contrast,
  repeated action paths; three negative panels (random/no relation,
  nonorthogonal expansion, position-independent law) rejected.
  All six preregistered gates pass on corrected rerun. Original
  compute gate failed; no claim original untouched hold passed.
- Exploratory new structured laws: normalized endpoint noise .005
  accepted 3/3, path MSE 1.71e-6 to 1.86e-6; .02 accepted 3/3
  (MSE ~.0010–.0012); .08 and .20 rejected 6/6. These are detached
  fresh law seeds on the same archived source arrays, not new
  physiological observations. No measured latency/energy claim.

## Reproduce

From repository root (Python 3.12, numpy==2.3.5,
scipy==1.17.0, scikit-learn==1.8.0 for source bridge):
```sh
export OPENBLAS_NUM_THREADS=1
python experiments/relational_fiber/position_audit.py --blue-root experiments/knowledge_core_unification/blue_capacity --out rfc20.json --checkpoint-dir rfc20-checkpoints
python experiments/relational_fiber/position_noise_audit.py --blue-root experiments/knowledge_core_unification/blue_capacity --out rfc20-noise.json
E="$PWD/experiments"
export PYTHONPATH="$E/knowledge_core_unification/vendored_frontier:$E/knowledge_core_unification/core:$E/relational_fiber:$E/multidimensional_knowledge/fabric:$E/multidimensional_knowledge/fabric/integrated"
python -P -m unittest discover -s "$E/knowledge_core_unification/operator_position" -p 'test_*.py' -v
```

## Next gate

RFC21: train on actual source-qualified per-hop native observations
from a bounded read-only hook, role/position span permits and measured
closed endpoints. Hold entire documents, repeated/novel relation and
position combinations, compare Blue fixed tag and RFC19 static/router
at equal source budget; add shock/novelty and uncompensated runtime
latency/VRAM checks. Integrate with native ledger only after independently
pinned source trace, execution lease and review. No automatic promotion.
