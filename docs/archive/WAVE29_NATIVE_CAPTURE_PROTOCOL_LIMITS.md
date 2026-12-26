# Native teacher-forced capture and production generation

Historical `teacher_forced_likelihood` policy is retained for scientific comparability.
A native capture receipt now declares `capture_protocol.id =
native_teacher_forced_likelihood.v1` and explicitly does not certify production
trajectory parity. An older receipt without the field should be treated as legacy
teacher-forced evidence, not proof of parity. This metadata does not change the
captured batch or install any weights.

## Concrete discrepancy

In `ziwago/organism/flat.py`, teacher forcing directly calls
`_prepare_language_query(..., use_ngrams=False, fast=True)` and
`_language_token_distribution(q_vec, targets[:pos], pos, ...)` at each
reference position. The production implementation conditionally calls
`release_fast_spike_adaptation` before query preparation, extracts role bindings
and resets SON before entering the beam. A selected non-EOS child calls
`_mark_fo_phrase_boundary` and `son_column.observe_and_reflect_step` with
its actual cortical output. Production also stops a branch when there is no
mesh event; the legacy diagnostic can still advance through a prescribed
reference. Releasing adaptation alone cannot establish equivalence.

The regression `tests/test_native_generation_protocol_seam.py` reproduces an
onset-policy discrepancy in a tiny integrated CPU fixture with deliberately
raised fast thresholds. It is not evidence that G3 has this discrepancy, nor
a language-quality result. It checks rollback on the very same instance.

## Required experiment before implementing a production-aligned replay policy

1. Preserve exact original anchor SHA and separate executing source SHA.
2. Disable user-teaching side effects via the existing reversible evaluation
   transaction. Require one beam, one branch, native preparation, explicit
   no-recovery budget; record early recall/no-mesh/EOS route rather than
   pretending such an arm traversed the same steps.
3. Refactor production preparation and commit into shared methods only with
   independent golden tests of existing output/state. A new named replay
   protocol must pin release_adaptation, query preparation, reference-prefix
   commit, FO, SON and recovery semantics.
4. Force a *legal* token through production's shared candidate commit seam,
   not via emitted-text substitution. Terminate on an unavailable forced token
   or event; never synthesize spikes or silently continue after production
   would stop. For a prefix equal to actual production choices, compare
   raw full-vocabulary logits, physical tick IDs/zone events, and pre/post
   selected-branch state at each position. Repeat on the same restored instance
   and include eventless, punctuation, and EOS cases.
5. The separate historical teacher-forced and production-aligned arms must
   retain distinct IDs and capture digests. Both remain diagnostic until exact
   G3 validations and held-out free-generation improve.

No new production-aligned path is enabled by this change. The remaining blocker
is a tested shared production commit seam, not a missing reset flag.
