# CLS memory wiring in the live v20 SNN

## Memory systems are distinct

The live language path contains two different CA3-like stores:

1. `DendriticPlateauMatrixReadout.w_ca3_attractors` stores language query poles;
   `w_episode_trace` associates each pole with its observed target-token sequence.
   Conflicting sequences for the same pole mark that address ambiguous, so the
   apical path abstains instead of silently selecting the most recent answer.
2. `DualHippocampus.episodic` is the organism's EC→DG→CA3→CA1 episodic memory,
   with VSA-DHT and HippoRAG concept indexing. Its recall output is not itself a
   token candidate scorer.

They must not be described as a single memory bank. The language readout is the
direct route to word selection; DualHippocampus supplies episodic state,
associative recall, concept links, and sleep replay.

## Intended Complementary Learning Systems split

- **Fast collector:** DualHippocampus stores one language episode per unique
  observed prompt/response pair. Repeated exposure across epochs does not add
  another copy; token-level cortical credit remains independent.
- **Addressing:** the hippocampal DHT address uses the actual EC, DG, CA3, and
  temporal context codes. Lexical concept labels are attached at write time and
  can seed PPR retrieval.
- **SWR bridge:** during the gated NREM→REM transition, replayed language
  episodes train the readout's isolated `w_swr_dend_out` bank from their stored
  query and next-token targets. A nonzero replay update enables the existing
  apical reader; CA3's language pole and episode trace then address that bank
  during low-confidence token scoring.
- **Slow semantic bank:** `w_dend_out` remains the main learned cortical readout.
  `w_swr_dend_out` is a separate episodic cortical channel, not a copy of the
  semantic bank. The current implementation therefore realizes replay-mediated
  cortical episodic learning; it does not yet merge SWR weights into
  `w_dend_out`.

## Runtime policy and evidence

Before the periodic refresh was added, full `IntegratedOrganism.present()`
measured 21.96 s for a single short held-out case, versus 4.70 s for the fast
route, with 56 versus 0 DualHippocampus ticks.
Both produced the same epistemic fallback answer and EOS F1 0, so this run did
not show a quality benefit from paying for a full hippocampal tick per token.
The fast route therefore stays in use and now refreshes DualHippocampus every
eight owner-clock ticks, plus once at the end of prompt prefill. The interval
and whether the last fast step refreshed memory are exposed in hippocampal
telemetry. The refresh keeps organism state current; DualHippocampus recall is
still not directly added to language token logits.

After this change the same one-case fast run took 5.245 s, made 2 DualHippocampus
ticks, and still returned the same fallback with EOS F1 0. The small added cost
confirms that the fast path now refreshes memory; it does not yet show a
generation-quality gain on this checkpoint.

The seven-branch dendritic-tree ablation halved observed tree calls (56→28 in
fast mode and 224→112 in full mode), but the one held-out answer was identical
in all four conditions. This is an inconclusive quality ablation, not evidence
that the tree is redundant. A task with non-fallback token choices and enough
held-out examples is still required before deciding whether to remove it.

## Limits

The current SNN has no per-token role head, so role accuracy is not available as
a metric. SWR only opens when sleep chemistry passes its ACh/adenosine gates and
at least one replayed episode has a stored target sequence. Missing language
targets, replay updates, and apical activation are reported explicitly.
An older loaded episode without language metadata is still readable but cannot
write to the language apical bank. A language CA3 pole with multiple distinct
responses is also excluded from apical scoring until multi-trace addressing is
implemented.
