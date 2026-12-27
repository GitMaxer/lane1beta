# Wave38 — authenticated rollback before-images and learning-control preflight

Base `6a7390794a336a9ba889dcb72b88261a53503225`; CPU PyTorch 2.16. No G3, GPU, training run, checkpoint export or language quality claim.

## P0: same-length storage corruption invalidates rollback's previous claim

Flat disk snapshots used offset, shape and dtype, then verified only that the destination matched the bytes *read during repair*. An actual native SLL projector (516 × 600, 1,238,400 bytes) demonstrated the issue on an external backup-cache hit: the first stored FP32 value was changed from 0.0754847154 to 0.125 without altering the file size. The native bank was then changed by +0.5 in the real evaluation context. The old context raised its standard "disk-backed rollback restored them before aborting" error, but restored 0.125 and the full runtime digest differed from the true anchor. This is a fault-injection demonstration, not evidence that any historical G3 backup was corrupted.

The same backup infrastructure drives native evaluation, runtime restore and checkpoint transaction failure recovery. Record SHA-256 for each bounded logical chunk at backup creation. Before writing any repair into a tensor, scan its complete before-image and match the original stored digest list. Then verify each chunk once more immediately before copying and retain the existing raw destination verification. A damaged last chunk cannot overwrite an earlier chunk during a repair. Failure is explicit and the recovery artifact stays available for inspection; it is **not** asserted to be recoverable or safe to continue using. The digest metadata is process-local; this guards corruption relative to an independently retained expectation, not adversaries able to alter process memory or a standalone durable checkpoint format. Neither state schema nor cache fast path changes. An untouched cache hit still performs no disk read.

Source: [NIST FIPS 180-4, SHA-256](https://csrc.nist.gov/pubs/fips/180-4/upd1/final).

### Integrity cost (CPU, loaded shared cloud, operation-only)

32 MiB tensor, six counterbalanced measured repetitions after warmup, exact valid restoration in all runs. Median write old 71.028 ms vs new 131.879 ms; median repair 236.131 ms vs 491.866 ms. This is a noisy operation-level cost measurement while other CPU work was active, not an organism/GPU performance claim. The memory bound remains one existing chunk plus SHA-256 metadata, 32 bytes per chunk of up to 8 MiB. The added preflight scans occur only for a changed owner on exceptional repair; ordinary unchanged external-cache hits require no reads. Normal fresh captures must compute hashes, intentionally trading CPU time for integrity. No dtype conversion or hash weakening.

## P1: externally malformed neuromodulatory control consumes correct credit and partially updates the organism

Using the actual two-tick native SLL fixture from Wave36 (not mocked learning), `learn(..., modulators={"da":"bad"})` raised an error converting the effective DA control *after* applied changes to Cortex state, temporal encoder, and Mesh vector encoder. The outstanding score receipt was consumed and the result marked used. Effective DA was converted only after the apical/dendritic and representation update paths. NaN task modulation and nonfinite/invalid ACh or phasic DA were likewise not uniformly rejected before credit consumption.

Validate finite scalar task modulation, ACh and effective DA before native receipt consumption. Preserve the existing gated behavior for valid nonpositive task modulation and the distinction between absent phasic DA and explicit phasic DA. DA precedence and default values unchanged; unused tonic DA does not become a new requirement when phasic DA is present. For physical batch learning, the same control preflight precedes vocabulary growth. This change only addresses malformed control inputs: it does not claim that arbitrarily failing operations deep inside a valid learning step are generally transactional.

Four counterfactual A/B comparisons using the actual pinned old learn method and candidate, same seeded physical fixture, normal defaults, tonic DA, both DA forms, and unused malformed tonic DA with valid phasic DA: **4/4 exact MoE digest, SLL state digest and returned report parity**. No normal learning rule or coefficient change.

Research context: [Bellec et al., Nature Communications 2020, e-prop](https://www.nature.com/articles/s41467-020-17236-y) separates local eligibility traces and learning signals for recurrences. Preserving a valid unconsumed receipt when only external modulation is malformed allows retry of the original causal pairing. This is a software correctness requirement, not evidence that Lane1 realizes exact e-prop. Future work can explicitly compare measured tick-local credit response against external surrogate-gradient/adjoint targets with the same anchored organism.

## Validation

- 50/50 focused CPU checkpoint/evaluation tests (6 new including real ordinary/cache-hit evaluation and actual checkpoint transaction; damaged late chunk detected before any target write; untouched cache-hit no reads).
- 8 new native control tests cover malformed DA, NaN and infinity, retained full owner/receiver/receipt evidence and successful retry, and invalid physical batch controls preceding vocabulary growth. Existing 12 Wave36 causal score receipt regressions included.
- Additional V19 suite: 39 passed overall in learning/provenance/V19 test run, 6 failures, 9 setup errors. All six failures reproduced independently in an untouched archive of pinned main: five absent neuromodulatory reference fixture failures and one old apical learner assertion; the nine setup errors were missing GPT2 assets. They were not changed or concealed.
- No GPU, exact G3, autonomous pretrained language quality or long-horizon learning improvement claimed.
