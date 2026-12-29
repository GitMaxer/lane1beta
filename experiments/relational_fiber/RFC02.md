# RFC-02 — Emergent Multidimensional Role Geometry

Research-only extension of RFC-01. No native mesh, Genesis truth engine,
trainer, speech decoder, chemistry or checkpoints have been modified.

## Protocol

1. A past activity window contains a sparse list of directed, phase-indexed
   pulses and generic local state channels. Per-participant features are
   incoming/outgoing flux per phase plus state. Identity vectors, strings,
   row order, ground-truth role labels and target role count are not model inputs.
   Event alignment and phase boundaries are supplied by the experiment.
2. On TRAIN events only, fit a regularized linear predictor from past features
   to future features (self-supervised). With standardized X and Y,

      W = (X^T X / n + lambda I)^(-1) X^T Y / n.

   SVD of XW chooses the predictive output subspace U by retained energy
   (90% in this audit, max rank 16). Project current activity as
   normalize((x - mean_x) / scale_x @ (W @ U)). Precompute W @ U, so inference
   needs one low-rank projection. The full W is retained for research auditing.
   Future windows are not available to predict() or candidate_event().
3. Independently CALIBRATE the predictive model on distinct event IDs. Require
   at least 2% improvement in standardized future MSE over a mean predictor.
   Random future pairing is a negative control. The high-level caller must
   fit geometry on training only; RoleBank.fit can check event IDs provided
   to it, but cannot independently attest their provenance or where geometry
   was fitted.
4. Competitive plasticity creates provisional centers with a fixed maximum
   budget, local centroid updates and nearby-center merges. Consolidation
   counts distinct event IDs and gives each contributing event one vote.
   Calibration requires separate event support and determines conservative
   distance gates. Neither true role count nor role names are supplied.
   The model abstains on low signal, out-of-support activity or small margin.
   Gates are empirical distances, not calibrated posterior probabilities.
5. For novel activity, an append-only extension reserves two disjoint sets of
   event IDs for proposal and confirmation. A coherent, sufficiently separated
   pattern must pass both stages. At defaults: 12 distinct proposal events,
   6 independent confirmation events, 12 maximum total role slots. No known
   center or geometry is modified. Successful extension records used novelty
   event IDs; replay does not add roles. This checks distinct IDs, not semantic
   independence of external evidence. Native provenance/dedup must supply it.
   Snapshot IDs are scoped by a lineage hash; old role IDs survive extension.
   A new competitor can affect old predictions through distance/margin gates
   even though existing centers are frozen. Measure that explicitly.
6. RFC-01 interoperability: role_index() constructs a fresh scoped index over
   the same anchors and role IDs. candidate_event() emits an event only if
   all participants have directional activity and accepted role candidates.
   Receipt status is geometric_candidate, never asserted/verified. Its ID is
   namespaced by full snapshot digest. RFC-01's default exact() must not return
   it; an explicit candidate-status query can retrieve it. Provenance source,
   polarity, conditions and context stay attached.

## Learned role fibres

The continuous role coordinate u_r is a unit prototype in the learned
predictive subspace. For an anchor z_i, the virtual tensor fibre z_i ⊗ u_r
can be compared without materializing a per-occurrence tensor:

    K((i,r),(j,s)) = dot(z_i,z_j) * dot(u_r,u_s).

The exact RFC-01 role identity kernel [r=s] remains separate. Unlike exact
incidence, the continuous kernel can assign positive or negative affinity to
different roles. It is for ranking only, not relation truth or aliasing. Role
IDs are lineage-scoped; cross-snapshot affinity is not silently compared.
Role expansion preserves the base anchor matrix and all old prototypes. The
metric is frozen through RFC-02 growth; new roles beyond the learned subspace
can be invisible. Dynamic basis expansion and measured drift are future work.

## Reproduce

    OPENBLAS_NUM_THREADS=1 python -m unittest discover -s experiments/relational_fiber -p 'test_*.py' -v
    OPENBLAS_NUM_THREADS=1 python experiments/relational_fiber/audit.py --out rfc01.json
    OPENBLAS_NUM_THREADS=1 python experiments/relational_fiber/role_audit.py --out rfc02.json

5 deterministic trials: 320 training, 100 independent calibration, 140
held-out events each; six hidden functional motifs; identities shuffled per
event, disjoint identity namespaces across partitions. 12 flux and 48 generic
nuisance channels; independent noisy prefix/suffix pulse windows. A seventh
motif is withheld until a disjoint 70-event birth phase; 90 new events evaluate
growth. Separate 140-event shifted-gain/dropout tests per seed. Hidden roles
are used only for simulation and evaluation: one-to-one role mappings are
calibrated externally, and adjusted Rand index checks partitions.

Controls:
- same role bank with raw standardized features (fixed radius, so not an
  optimal raw baseline);
- raw and predictive spherical k-means with true K supplied to the baseline;
- matched-rank PCA with identical role-bank mechanism;
- flux-only role discovery (privileged removal of nuisance channels);
- identity-only oracle-K k-means;
- shuffled future predictive fit, mean-prediction MSE;
- repeat one event vs independent novelty support; replay already used IDs;
- corrupted pulses and permanently indistinguishable observations.

Local reference results, numpy 2.3.5: 36/36 combined tests. Six discovered roles
and rank five in every trial. 4,142/4,200 correct, 58 abstained, 0 wrong accepted.
Flux-only discovery: 4,150/4,200 correct (slightly better in this simple
family); raw oracle-K 3,991/4,200; matched-rank PCA 2,345/4,200.
Predictive oracle-K 4,200/4,200. Mean held-out standardized future MSE .8108
vs mean predictor 1.0014 and shuffled future 1.0142. The independent
predictive calibration rejects all five shuffled models.
Novel role: 450/450 abstained before birth; exactly one new role each trial,
443/450 correct after birth, 7 abstained. Old test predictions unchanged in
4,200 cases; old centers and anchor bytes unchanged. No births from duplicated
event or replay controls. Perturbed window test: 3,183/4,200 correct,
1 wrong accepted, 1,016 abstained. These are synthetic metrics, not language
accuracy. The flux-only control is an important limitation on claims of
benefit from the predictive compression. The fused projection costs 300 vs
3,900 theoretical multiply-accumulates per row for the observed 60→5
dimensions; not a measured runtime speedup, total-model or native GPU cost.

## Next gates

- Native, source-attested activity traces with no target leakage or parsing
  shortcuts; learned alignment and timescales rather than provided phases.
- Real role ambiguity (same participant multiple roles per event), nested
  events, variable-length events, open-world identity lifecycle.
- Held-out graph families beyond the single designed motif family, and
  persistent nuisance channels that are predictable but irrelevant to roles.
- Context-conditioned metric with low-rank local updates, longitudinal
  retention and rollback. Currently geometry fit is global ridge/SVD,
  prototype updates are local; no claim of fully local biological learning.
- Sparse production retrieval, serialization, version migration, collision
  guards, native paired evidence and measured compute cost before integration.
  Role proposals must never bypass Genesis truth/status conflict handling or
  structural/plasticity arbitration. No claim of speech improvement yet.
