# Qualified read: portable experimental integration candidate

This package is **inactive by default**. It contains no Ziwago
native runtime imports/hooks and no authority/target injection.
Dependencies: NumPy and Torch. The scoring implementation is
restricted to contiguous CPU IEEE FP32, 516 feature coordinates,
and a complete ordered vocabulary with at most 65,536 tokens.
Do not use the floating-point certificate for CUDA/TF32.

## Source-only pipeline

1. Obtain actual qualified source pairs from the native owner.
   Prior and current 516D FP32 observations must refer to the
   same acquired source, row and target. The target column is
   used ONLY in source calibration. Current feature digest,
   fact digest and actual source occurrence identity are
   explicit Binding metadata.
2. Build the immutable packed-only source Bank. Source-only
   scalar grid 0, .25, .5, 1, all original vocabulary rivals;
   exact first-grid tie rule and conservative direct fallback.
   Smallest source-certified codec or exact FP32 fallback.
   Zero/signed-zero rows retain their intended original bytes.
3. Optionally persist canonical V1/V2 snapshot. V2 stores
   essential metadata and reconstructs redundant digests.
   A trusted external ledger must retain the whole snapshot SHA.
   Do not treat a digest submitted alongside an untrusted file
   as trusted authentication.
4. Restore to a live owner with actual current source binding
   inventory, same full FP32 W raw revision and source registry
   epochs. CompactBank validates once with streaming verification
   (no temporarily retained per-row Record objects) and uses
   immutable bytes-backed row and offset arrays.
5. Native caller independently checks current source FactPermit
   and actual read-only exclusive owner evaluation. Only then
   call CPUScoreLease.score with the actual base feature and
   current Binding. If scope mismatch returns None, use native
   unchanged. If result.allowed is False, the returned scores
   are from the native-style baseline read; no packed correction
   applied. If True, actual corrected score tensor reused once.
6. Close score lease and bank at the end of the scope. Lease
   validates full original W digest at open/close and normal
   tensor version per call. It does NOT arbitrate arbitrary
   external writers: mutation through an untracked tensor alias
   may be detected only at close. Native caller must retain
   actual exclusive evaluation/permission and verify live owner
   and fact before/after. Never reuse expired bank across owners.

## API outline (caller-supplied native data)

    from qualified_read import (
        Binding, SourcePair, calibrate_bank, freeze,
        restore, CompactBank, CPUScoreLease,
    )
    from qualified_read.score import raw_sha

    # All named inputs below are independently witnessed by caller.
    revision = raw_sha(W)
    pairs = [SourcePair(binding, acquired_target, prior, current)]
    bank, calibration_report, ambiguous = calibrate_bank(
        owner, W, revision, registry_epochs, pairs
    )
    snapshot_bytes, snapshot_sha = freeze(
        bank, owner, revision, registry_epochs, version=2
    )
    # Persist snapshot_sha in a trusted, owner-approved metadata ledger.
    compact = CompactBank(
        snapshot_bytes, trusted_snapshot_sha, owner, revision,
        registry_epochs, independently_current_bindings,
    )
    lease = CPUScoreLease(
        owner, W, full_ordered_token_ids, revision,
        registry_epochs, compact,
    )
    # Independently check current native source permit/actual row here.
    result = lease.score(owner, W, revision, registry_epochs,
                         current_binding, actual_base_read)
    # None => unchanged native path. result.allowed=False => baseline scores.
    # No target or winner is injected into native decoding.
    lease.close()
    compact.close()
    bank.close()

The snippet is conceptual, not a native integration hook.
Binding equality, hash integrity, CPU numerical winner proof and
actual semantic correctness are separate. A bank or snapshot can
NEVER grant native FactPermit or establish the truth of a claim.

## Evidence

- Y178: two already qualified actual source cohorts, 72/72 exact
  scalar coefficient/delta bytes and full archived score hashes;
  isolated calibration 1.95–2.37×, scratch −72.7%.
- Y167/Y181/Y182: exact packed records and source snapshot
  lifecycle; actual V2 corpus full file 22,075/18,786 B versus
  equivalent all-FP32 V2 79,412 B each.
- Y171/Y172/Y176: actual72 full CPU FP32 read/score digests,
  tightened per-rival certificate covers all 72, one accepted
  full projection; measured 1.85–2× scorer component before
  tighter certificate. Does not mean all72 are correct answers.
- Y187/Y189: immutable compact storage, synthetic distinct
  32,768 identities with actual correction-value distribution,
  retained 18.885MB vs45.958MB packed objects; lookup 1.66×.
  Streaming validated open peak21.51MB vs65.77MB and 1.68×
  component. No native large-scale knowledge or RSS claim.
- Y163: independent real native packed source correction 24
  vs22 complete, same correct cases as FP32, all4 unsupported
  actual future queries unchanged. Different experimental runner,
  not proof that this portable package is already a live hook.
- Y198: summary-only CPU certificate preserves all72 scalar values
  and actual read/score digests; isolated peak scratch −20.14%,
  modest 1.03–1.12× certificate-only timing. Full-bound diagnostic
  unchanged. Combined22 focused tests pass.
- Y185: conservative source semantic transfer proof misses all
  four native recovered cases. Do NOT equate numerical winner
  preservation with semantics or authorize inference by target.

Run isolated unit tests from yellow root with PYTHONPATH=y176,
and actual archive diagnostics in their own phase. Production
integration requires native current source and exclusive
read-only owner checks, full relevant CI and maintainer review.
