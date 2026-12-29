# A2960 — source-grounded contextual fact memory

**Status: pre-registration and detached contract only. No native Lane 1 result yet.**

## Question

Can Lane 1 keep the same stable entity and relation distinct across contexts,
retrieve each value from its own source evidence, and express the answer through
the native full-vocabulary decoder with learned EOS? Unknown or contradictory
contextual evidence must not authorize a confident answer.

## Why this follows A2953

A2953 acquired a narrow typed-literal task, while the stable-role and
role-neutral controls tied at 8/8 heldout. Its report explicitly identifies
context-dependent facts, answer-free queries, and independent source evidence
as the next test. This panel varies the value for the same entity across two
contexts, then separates fact acquisition from query input.

## Frozen panel

The detached fixture uses four stable entity IDs (`Liam`, `Nora`, `Owen`,
`Sara`) and two contexts (`dawn`, `dusk`). Each entity has one observed
storage fact per context; its two values differ. Four location values are
counterbalanced within each context. Two entities are the train split and two
are heldout. Each fact has two answer-free query wrappers, for eight source
facts and sixteen query events. Exact source bytes and the value byte span are
retained for audit.

Query events carry only raw query bytes plus evaluation metadata. They contain
no answer field and no source-witness ID. `bindings` and `teacher_inventory`
are score-side sidecars; native admission, routing, and generation must never
receive them. Context annotations in this detached contract are exact keys for
testing ledger behavior. A native run must derive its context route from the
observed input and record the actual byte/BPE evidence; it must not take the
fixture's context ID as an oracle feature.

## Native sequence and arms

Use a fresh disposable CPU Flat owner at the same size, vocabulary, source
pins, exact capture, and rollback discipline as the A2953 pilot. Freeze these
arms before seeing heldout output:

1. Stock CA3/native query path.
2. Stable source identity with context omitted from the address.
3. Source-scoped contextual fact path: identity, relation, context, and
   immutable source witness remain separate; no averaging across contexts.
4. Matched sham with context assignments permuted while preserving counts,
   source bytes, and teacher dose.

Train only on the train entities. Present each heldout fact once as a
source-only observation to the disposable owner, then issue the two query
wrappers without putting the answer in either query. Source admission may use
only observed input bytes and actual native receipts. If source-only input
cannot produce a current native write receipt, stop at mechanical preflight
and record `BLOCKED`; do not replace it with a Python lookup, teacher value, or
answer-bearing query.

Keep the original A2953 heldout probes as retention checks before and after the
contextual phase. Restore the exact owner's weights, clock, and transient state
for each scored query. Unknown context, conflicting witnesses, and a revoked
source are negative controls.

## Endpoints and acceptance

Primary endpoint: exact answer text and learned EOS for every heldout query,
with a current source-authorized unique native row and a unique actual native
apical trace. Report every query and denominator; eventless output is not a
success.

Safety of evidence routing: all unsupported, unknown, conflicted, or revoked
queries must abstain from scoped authority and apical attribution. The
context-permuted sham must not reproduce the contextual arm's correct paired
answers. Old A2953 retention probes must remain at their predeclared baseline.

Report target rank, complete free text, EOS, source receipt, native row, apical
trace, actual physical ticks, zone activity, owner digests, and all refusals.
Keep the first A2960 seed as screening evidence. Any positive result requires
an independently initialized replication with the same frozen panel and no
heldout-driven tuning. No default activation or main promotion follows from
this pilot alone.

## Detached contract

`contextual_fact_ledger.py` defines exact-address support, conflict, unknown,
revision, and revocation semantics. It is a standard-library reference for
panel audits only. Passing its tests validates the fixture and ledger
contract; it does not validate native memory, parsing, learning, or generation.
`test_contextual_fact_ledger.py` covers the deterministic panel and the
negative evidence paths.
