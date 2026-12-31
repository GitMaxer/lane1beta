# Stage 9 — Event-Latched Recurrence & Factor-Local Context Geometry (initial donor)

Started after publication of Stage 8 at `7b6f7932f966576a0945cbc9775b1ce625e49f99`.
This experimental package is tested in a separate checkout of common Wave17
`71b25377522fa0ae8b27dd7034582876d52f50f7`. Runtime code and master checkpoint
are unchanged. No production activation; no external model or teacher.

## Two falsifiable mechanisms

1. **Latched causal recurrence.** Stage8 changed nominal retention only on
   eligible incoming events, when fresh projected activity often dominated
   recurrence entirely. A bounded recent source receipt now latches only
   after a real native final zonal winner, a nonzero prior field, awake state,
   and current projected novelty relative to prior. For a finite novelty n,
   credit is n/(n+0.05). On at most the next two *silent* recurrent ticks,
   nominal retention gain is 1-0.30*credit*(0.65^age). Any new incoming spikes,
   missing prior, or non-awake state clears the prior latch before a new
   qualification. No current event's retention is changed by its own latch;
   no synthetic source/winner. The native integrator keeps authority.
   Compare exact same-tick stock counterfactual, full stock, Stage8 instantaneous,
   fit-fixed same receipt gate, and cue-subspace-preserving Gram sham.
   A change in strength is not necessarily a change in winners.
2. **Factor-local input subspace.** Whole-clause geometry conflates evidence
   of sense and time. Seven bounded position-based windows are calculated
   from the real byte-aligned BPE trace: entire context excluding target
   predicate, first 3/5/8 tokens, 4-neighbor, right, and context after first
   five tokens. Fit ridge discriminant per factor on actual native 64D
   token geometry, lexical hashed form, or hybrid; an explicit unknown class
   is included. Select window and confidence/margin thresholds on separate
   calibration sources only, zero *calibration* wrong admissions. Each factor
   recovers the original typed field through both actual HKB widths; combine
   only non-overlapping qualified masks. HKB owner is read-only at held time.
   Native/lexical/hybrid full-context ridge are matched controls. The 27
   new known and nine new vague held clauses are disjoint from Stage8,
   including nine unseen sense×phase combinations. Their time expressions
   have overlapping lexical roots with fit phrases, so this is not a test of
   generalization to arbitrary synonym families or unstructured world facts.

There is no inflation of HMCE dimensions from vertex or window count.
Projected semantic factors are independent and are represented in the existing
64 canonical category axes; HKB expansion is the actual common 256/512D
memory. The linear diagnostic is a supervised sensor mechanism, not a
native cortex language decoder. No predicted composition is written as factual
knowledge. Conflicting or absent components result in abstention.

## Reproduce

Use the original GPT2 assets (checked by scripts) and a disposable checkout
of Wave17; copy Stage8 and Stage9 packages into it, leaving the integrated
earlier stages untouched. Use the same single-thread CPU environment described
in Stage8 README. Run sequentially:

```sh
python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_stage9.test_trace experiments.knowledge_core_unification.hmce.vsa2_stage9.test_local experiments.knowledge_core_unification.hmce.vsa2_stage8.test_stage8
python -m experiments.knowledge_core_unification.hmce.vsa2_stage9.native --out /tmp/phase9.json --raw /tmp/phase9.jsonl --seeds 8311 8317
python -m experiments.knowledge_core_unification.hmce.vsa2_stage9.local_readout --out /tmp/local9.json --raw /tmp/local9.jsonl --seeds 8311 8317
```

This is a first research iteration, not the completed Stage9 program. Needed
next: source-specific delayed credit on the actual winning sparse edges,
matched-dose and source-scrambled controls with divergent event histories,
independently held meaning probes, projector-only/dendrite-only actual speech
ablation, and public semantic chart discovery qualification.
