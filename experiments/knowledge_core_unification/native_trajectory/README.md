# RFC-21 — Native Trajectory-Grounded Semantic Operator Plasticity

Target: multidimensional, stacked on #78 (RFC20), #76, #73.
Research only. No native runtime, chemistry, mesh, apical, W/decoder,
token generation or source authority changes.

RFC20 recovered known constructed operator laws. RFC21 asks whether
**measured native closed-window state transitions** support a reusable
operator, independently of target tokens and the static path address.
The first native evidence source is Blue03J seed3097: actual 4×256 native
static and position-bound path arms, 96 post-A free source episodes
(48/arm), same pristine initial anchor and 960 train clocks/arm. The
existing experiment is known-path association; this does not turn
physical ticks into individual relation-symbol hops.

## Data boundary

`blue_archive.py` reads only exact committed Blue03J gzip files. It
pre-pins compressed and uncompressed SHA256 and owner hashes, verifies
source/role/ordered UTF-8 literal spans, recorded BPE source IDs and
ordered subsequences, exact source-qualified cleanup, native selected
row/unique apical and actual contiguous physical tick receipts, paired
anchor and terminal rollback. Actual BPE reversibility was checked in
the original reviewed capture; RFC21 does not independently reconstruct
tokenizer vocab bytes. Negative/revoked source panels must have no row
authority and are never fit data. It selects first five mesh activity
tensors from EVERY post-A episode (including early EOS, wrong answer,
silent/incorrect cases) with no teacher, response, winner, logits or
target IDs in model input. A missing tensor, shape change or receipt
mismatch fails closed; no endpoint reconstruction or substitution.
The current source archive is retrospective read-only, not an
authenticated live native lease. Extracted source pin binds the
archived document, revision, path, physical frames, source/owner.

## Model and calibration

Let x be a measured native mesh state, B the fit-only low-rank
displacement basis, C the fit-only state basis. A detached candidate:
```
f = [1, (x-mu) C / sigma, physical_step, path_order, source_role,
     source_role_and_path x physical_step]
x_next = x + clip_radius(B (W^T f) * delta_scale)
```
B, C have rank <=8. Equal number of first-four transitions per document,
fixed normalized ridge=.25, bounded per-hop displacement (1.25 times
largest fit-only transition). No dense d×d operator or global
connectome motion. No norm-preservation claim for native nonorthogonal
dynamics. An orthogonal projected comparator is fit from the same
native observations; RFC20 fixed Blue role operators are not valid
ground truth for mesh dynamics. Other controls: persistence, phase
mean, state/phase residual and source-label shuffle. Open-loop
one-step and genuinely recursive four-step predictions are scored
against actual subsequent measurements. Recursive prediction sees
only the first measured state and source role/path; phase advances
locally, no future input or actual intermediate states.

Source-conditioned candidate must beat strongest CAL control by >5%
on BOTH errors, no CAL document harm >5% on either metric. No hold
tuning; fit template0, CAL template1, HOLD template2 (known entities
/new wrappers). Separate disjoint entity-pair folds measure *raw
shadow* zero-shot, never grant effective authority to unseen group.
The stage-wise bank begins with pair0 FIT/CAL, adds pair1 FIT only
in a bounded shadow transaction, then qualifies with pair1 CAL and
protected old CAL, and requalifies their union. Rejected observations
remain reserved and cannot leak into HOLD; no current bank mutation.
Known group admission is deliberately conservative, not proof of
autonomous generalization. Checkpoints replay exact staged transaction
from observed states and independently pinned digest; no authority
reinstated. Each arm is independent, no cross-owner training.

## Evidence and limitations (local)

- Exact pinned Blue aggregate summary preflight executed: static
  48 post-A sources / 411 physical ticks; position 48 / 429. All
  96 have >=5 ticks and qualified source/unique trace, expected
  first-five 384 actual adjacent pairs, subject to raw tensor audit.
  Native held prior Blue results 7/16 vs 15/16; NOT RFC21 results.
- New synthetic mechanics 8/8 tests, existing 350/350 relational,
  8/8 RFC19 bridge, 5/5 RFC20 bridge (371 total). Exact replay, target
  independence, changing held intermediate states cannot change
  recursive prediction, ordered source distinction, source/BPE/tick/
  tensor tamper, foreign cohort & duplicate document/receipt, atomic
  contradictory update rejection, no held fit.
- Positive synthetic law: wrapper rollout MSE .030905 vs persistence
  .317350, consistent update accepted; raw new-group predictions agree
  but effective coverage zero until source group calibration.
- Adversarial synthetic law reverses dynamics for the unseen entity
  pair: original zero-shot effective rollout MSE .884967 vs
  persistence .317350; this is a genuine failed generalization gate.
  Added explicit calibrated-group admission (before native frame test).
  Corrected synthetic rerun keeps raw .884967 visible, unseen group
  effective .317350 and coverage 0. Contradictory incremental proposal
  rejected; prior bank remains intact (coverage .5, effective .174128
  over old/new groups). Initial and corrected evidence retained.
  Effective prediction requires an independently calibrated exact
  (entity-pair group, source role, ordered path) slot, not marginal
  role/path support plus an unrelated calibration in the group. Raw
  shadow predictions of uncalibrated combinations remain reported.
  A rejected update exposed its fit/calibration identities to selection;
  subsequent held documents in those groups are seen-group shadow
  diagnostics, not disjoint-entity holds. All exposed identities are
  excluded when disjoint_entities is requested.
- Large Blue gzip objects could not be transferred through current
  connector (transport closed); **actual raw native trajectory fitting
  has NOT run locally**. Dedicated GitHub Actions job reads exact
  committed gzip files, verifies source/shape/continuity, and runs all
  splits and transactions. Workflow integrity must pass; admission
  may legitimately fail; no fabricated native error/gain. If physical
  mesh tensor schema fails, stop and inspect, not synthesize.
- No PyTorch/actual new owner launch in this environment. No proof of
  native speed, energy, speech, new real facts, per-relation hop,
  or cross-owner generalization. No automatic native promotion.

## Reproduce

From repository root, Python 3.12 and numpy==2.3.5:
```sh
export OPENBLAS_NUM_THREADS=1
D=experiments/knowledge_core_unification/native_trajectory
B=experiments/knowledge_core_unification/blue_path_native
python -m unittest discover -s "$D" -p 'test_*.py' -v
python "$D/trajectory_audit.py" --blue-root "$B" --summary-only --out rfc21-summary.json
python "$D/trajectory_audit.py" --blue-root "$B" --out rfc21-native.json --checkpoint-dir rfc21-checkpoints
```
The dedicated workflow uploads results on failure as well. A future
fresh native experiment must use exact reviewed Blue capture helper
and actual owner rollback; approve new raw/source/runtime pins before
ingestion, verify per-relation measured native traversal via a genuine
hook (not inferred from decode positions), actual runtime latency,
memory, old/new source retention, RFC19 shock and G3 CPU/T4 parity.

## Updated shared receiver

The shared branch advanced to 85c3a62fb86fd8e985120e0de0a80045d339a35f
during this iteration, including RFC19, hardened input ambiguity,
source-lineage reading and additional contextual/native credit pilots.
The merge preserves those files and their updated RFC19 CI paths;
RFC20 and RFC21 remain stacked opt-in research. For future live
trajectory ingestion reuse SourceRefLineageReader (currently wired
through LineageBoundRouting) in the source-qualified owner lease.
RFC21 archive pins cannot manufacture or backdate such live proofs.
