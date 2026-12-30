# Adaptive residual subspace selection and evidence diversity

This optional Wave15 experiment extends the real residual operator package.
Theta's rank is no longer supplied by the generator. Before M acquisition,
candidate ranks 2, 4, 8, 12, 16, 24 and 32 are evaluated using SVD of paired
residuals on fit groups and projection error on independent selection groups.
Choose the smallest candidate with fit and selection residual squared-energy
loss ≤1e-4 and worst selection ≤1e-3 in this fixture. Candidate ranks and
thresholds are fixed before the panels. All fit/selection/prior-selection
source, group and cue pins enter Theta's exclusion inventory. Rank is a
mathematical subspace dimension, not number of semantic categories or
vertices. Thresholds measure representational coverage, not fact truth.
A selected Theta remains immutable; any replacement creates a new generation
and requires fresh M fitting and independent qualification.

## Results (NumPy 2.3.5 CPU)

Separate seeds 814081 and 814087, real working widths 256/512, true rank
4/8/12/16 unknown to the learner. Fit and selection use distinct rotations
(noise .001). Of 16 worlds, 15 selected the exact latent rank; one rank16
world refused rather than allocating more coordinates. In that case the
rank16 fit residual loss was 3.24e-7 but selection loss 2.86e-4; rank32
still 2.76e-4, i.e. more dimensions did not repair insufficient observed
residual coverage. Preserve this failure, no post-hoc relaxation.
Independent new M (new rotation, noisy fit and validation) held transfer
360 correct / 0 wrong / 24 refused across 384 queries. Correct threshold
relative squared error <1e-3. Independent full-width residual nulls were
refused in 4/4 worlds. These are structured synthetic fixtures, not a
general rank estimator or evidence of native acquired knowledge.

## Evidence diversity, not sample count alone

A separate constructed rank16 panel begins with 48 fit observations whose
operator moves only 8 of 16 latent directions. Initial independent full
rotation selection refuses 4/4 worlds. An equal additional evidence budget
(48 pairs) in the same orientation still refuses 4/4, while 48 pairs of a
complementary rotation admit rank16 in 4/4. Both branches use the same
fresh independent final selection panel; prior selection receipts are
excluded from M and not reused as fit/selection. The supplier chooses the
complementary intervention in this synthetic experiment; this is **not**
autonomous discovery of what to measure. Following newly qualified Theta,
independent M on different relation yields 96 correct / 0 wrong / 0 refused
held queries. This supports acquisition of diverse observations before
enlarging width, not arbitrary width growth or guaranteed future transfer.

Run:
```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.adaptive_benchmark
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_adaptive_basis
```

All 2/2 tests passed in isolated in-memory Python (1.145 s), including
fit/selection/old-selection disjointness and no residual evidence.
No native activation, runtime edits, fact authority or storage speed claim.
