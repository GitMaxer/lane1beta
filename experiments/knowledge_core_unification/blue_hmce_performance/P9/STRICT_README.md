# P9 normalized native qualification — strict companion

This is a detached, conservative evidence-gate companion to the unchanged donor P9 implementation from Blue commit e204ae6987613dc79ee0bbf59e4bfa6d15044b9e. It neither creates a native owner nor invokes a model, training, source routing, or response generation. Expected targets are used only for evaluation of independently audited native observations. No release permission is ever inferred.

## Independently reproduced gaps

The original 12 P9 unit tests pass. Two additional controlled synthetic truth-table counterexamples nevertheless returned `RESEARCH_GATE_PASS` in the exact original evaluator:

1. A previously exact old-answer source is still present in old_post, but its expected target becomes null. The original `matched()` excludes the pair, does not count it as missing or lost, and returns old_instance_retention_exact PASS. This is not a newly acquired source, but disappearance of previously known target evidence. It must block qualification.
2. A comparator arm has complete=False, restored=False and missing post score association. The original candidate gate checks its own complete/restore/joins but not all comparator predicates, so the synthetic candidate still passes. No controlled superiority can be claimed over incomplete/nonrestored or unobserved evidence.

These are gate counterexamples, not claims that actual historical P9 negative science was erroneous or that any native model was trained. Preserve the donor original scorecard and all native negatives unchanged.

## Companion behavior

`qualification_strict.py::evaluate_strict` first invokes the original evaluator on a bounded normalized index, then adds explicit checks; it never upgrades an original refusal. It requires exact typed SHA-bearing identities (same-context comparisons remain original), verified complete/restored/teacher-authority-absent comparator arms, strict physical and score booleans and audit digest for candidate/control/direct evidence, exact pre/post/old source target/split cohort matches between candidate and controls, exact old source cohort and every prior target-bearing source continuity. A vanished previously known target/old answer is MISSING rather than success; changed target/split or wrong old answer fails. Independent direct pristine/acquired evidence must retain exact source-target/split cohort and typed joins. Newly introduced supervisor targets are not old gains: they require separately declared diagnostic/new cohort; there is no hidden answer routing. Candidate and controls' prior target-bearing sources cannot vanish or change split during a strong qualification claim. Unknown targets remain diagnostically allowed without accuracy denominators. Source counts, arm count, token inventory and pair work are bounded; malformed expected IDs refused. Original dose, coverage, exact full-vocab learned EOS, paired role/query and independent-seed tests are not weakened. An independently verified adapter is still necessary; a normalized input file alone does not authenticate these claims, and the companion is not a raw receipt auditor or a protection against malicious arbitrary Python calls.

Exact original donor hashes:
- qualification.py SHA256 bb088448137cafa28e01956e99d0e8e2ecc8af3918977a5843de0489a4baeb5b
- test_qualification.py SHA256 d76cbd3fa6e0722495a3637b037fc4bc8ea1d76ead9682d1ac81026066a2a132

Companion:
- qualification_strict.py SHA256 08d206b57bca0d48dbf25b17db12d86a05c4da7137a5a9cf8280f95ac6edeace
- test_qualification_strict.py SHA256 0f670bca981cbcb742ecd704d28f4d072f602d7d8a706a4dfc6d10821ac6597e

Place these two new files beside the frozen P9 files. Do not overwrite or patch the historical donor sources, manifests, normalized index or scorecard. Run:
```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest -v test_qualification test_qualification_strict
```

Independent actual execution: 23/23 tests passed, including original12 and new11. Synthetic all-pass stays a narrow RESEARCH_GATE_PASS and release_permitted false; old target disappearance, incomplete/unrestored control, truthy rather than typed join, missing control source, changed comparator target, missing direct score, malformed identity, hidden teacher authority and unverified adapter all block. Native historical P9 receipt index was not downloaded to local files or re-executed by this companion run; original actual report had only NOT_QUALIFIED comparisons and the companion cannot upgrade them. Before using on a new native cohort, feed only independently verified actual adapter output and publish separate companion output instead of rewriting historical receipts or claiming stronger native science.
