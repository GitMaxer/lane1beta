# Wave49 — Causal Recall Recovery (research only)

## Wave48 measured source

[Wave48 CI #252](https://github.com/GitMaxer/lane1beta/actions/runs/52158787176):
2949 CPU contracts, 1006 Night Lab native, 2 Wave47 and 4 Wave48 native
diagnostics, 8 skipped, 43 subtests; 6903 collected. The six paired priority
extremes kept 1 fresh + 1 carried event under allocation, vs 0+2 or 2+0
under Wave46, with equal FF weight hashes. Low ATP preserved both receipts
and their queue hash through four holds, with zero replay attempts. In
the sequential cap-two fixture Wave48 matched Wave46 (2/2 new events
in block one, 1/2 in block two; one carried event preserved). Every arm
had 28 empty committed EOS and 4 `no_mesh_event` observations across
repeated boundaries. No correct protected baseline or demonstrated
trained-task recall. Actual JSON artifact:
[Wave48 native measurements](https://github.com/GitMaxer/lane1beta/actions/runs/52158787176/artifacts/17996001013).

## Native boundary and causal question

In Flat the contextual token path produces a temporal mesh decoder
distribution; the beam ranks its raw logits without post-mesh score fusion.
A physical final zonal event is required for a native commit. A learned EOS
is an ordinary learned token, never a heuristic stop flag. A wrong or early
EOS can be a Mesh argmax or the committed search alternative. A silent
physical window is not an EOS decision and must not receive a fabricated
score.

`ziwago/organism/recall_probe.py` adds a scoped read-only native diagnostic
owned by the exclusive evaluated Flat. No checkpoint fields, live policy or
production defaults are changed. Only inside the scope the actual
`IntegratedOrganism._tick_impl` admits and counts physical ticks
(including speculative branches), captures native per-zone refractory
summaries, and optionally changes one existing column input after extended
chemistry. It never amends logits, forces wake, inhibits an EOS token, or
writes learned tensors. `Flat._language_token_distribution` adds passive raw
EOS rank (native vocabulary tie-break), EOS and best non-EOS scores,
signed margin and physical frame evidence to the selected branch ledger.
Eventless logits receive no rank. Beam commitment remains the native owner.

## Seven preregistered arms

From the same exact anchor, in `evaluation_context(strict_content=True)`:
- baseline and baseline repeat, native greedy decoding, identical flags;
- AHP explicit H1 block 0.80 (>0.65 selects the existing explicit block
  instead of the column's histamine fallback). The engineering intervention
  is a receptor override, not a measured optimal treatment or guaranteed
  attenuation relative to all baseline states;
- GABA tonic multiplier 0.75 on the native value, not removal of inhibition;
- turn off token-level episodic evidence and CA3 apical feedback using
  existing flags. Overall hippocampus and query preparation are not ablated;
- +1 bounded recovery window on native silent-token path;
- beam width/branch factor 2, native search; count actual executed physical
  ticks separately from selected trajectory clock.

The AHP/GABA options act on awake ticks including query prefill, so later
effects are total pathway interventions, not a fixed-state decomposition
of a single decoder tick. The actual source block and GABA values are
recorded; AHP conductance, calcium, ATP and blocked/emitted populations
are read from native per-zone frames. No claim of isolated AHP mediation
without matched downstream conductance evidence. Baseline repeat checks
all compact receipt values, not just output. The experimentally chosen
0.80/0.75 levels were fixed before measurement; not tuned on the panel.

`tools/probes/causal_recall.capture_causal_recall`: independently pinned
panel, registered native response IDs, exact source preflight and restoration
per arm, trainable owner digest before and after each arm. Physical tick
budget counts speculative execution at admission; wall time is cooperative
between arms. Refuse external callbacks and live learning. Targets are used
only after free generation; report exact correct, incorrect or unavailable
and actual text, first decision stage, gained/lost event, avoided premature
EOS versus complete recovered recall. No automatic policy selection.
An intervention that changes the first token but does not produce the exact
response with committed EOS is not recall recovery.

## Native experiments

CI uses a small fixture with synthetic vocabulary, short two-tick native
windows, and two real native train pairs before the causal probe on their
own prompts and two independent protected prompts. Full matched
causal report contains all 28 free-generation runs, no fabricated
training/channel metrics. A tight budget rejection must restore the
source; numerical rank and tie invariants tested.

Separate same-anchor capacity 4/8/16/32 sweep reuses the six Wave48
sequential regimes with two pinned blocks, actual natural short cycles,
and exact source restoration. Report overflow explicitly: cases with spare
capacity do not test the allocator's oversubscription rule. Small synthetic
fixtures cannot establish semantic memory or full organism recovery. Full
trained checkpoint, independent held-out evidence and GPU measurement remain
unavailable. No production enablement, release, checkpoint installation
or master changes.
