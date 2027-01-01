# Frontier 03.1 — Representation Geometry

## Research question and source boundary

Can native Ziwago preserve meaningful distinctions through its sensory,
CA3/preparation and physical readout routes, and keep structurally equivalent
input variants closer than counterfactual meaning changes? The experiment
locates observed geometry changes; chronology/distance alone does not establish
which component causally loses information or limits all future learning.

Frontier 02.5 isolated address interference at zero ticks; 02.6's three native
gain factors all failed physical STOP credit and retention. Those are different
causal questions; 03.1 does not assume that representation explains them.
See [02.6 evidence](https://github.com/GitMaxer/lane1beta/actions/runs/52394955062).

New architecture research branch independently based on main
`7a30b5f6a17fd754ae465d53cf2972f32e7eccf7`. Compared with the 02.6 native
runtime, only `ziwago/core/criticality.py` differs among 233 Python package
files. We do not reuse the previous source qualification or claim exact
cross-version parity. CI verifies no changes to `ziwago/` relative to the
pinned main commit; record actual checkout/runtime SHA, fixed CPU setup.
No master checkpoint, private corpus, external trained decoder or production
runtime changes; genuine fresh native Flat owners (not archived states).

## Fixed two-state / two-mode design

- Fresh Flat 4x256, seed 1885, native Coincidence SLL, public GPT-2 BPE hash
  pair, ordered 50,257 Mesh output IDs. Train the same 3 x 12 lexical A
  presentation schedule as 02.6, actual spiking/dendritic/hippocampal modules,
  native full training windows. A train-only fixed four prompts; separate
  8-case A exact+EOS acquisition/heldout measurements before/after; record
  whether the original A acquisition gate passes. Report after-presentation
  geometry even if it fails; never call that successful acquisition.
- Four panels: fresh/post-A x native/consistent. `consistent` is the existing
  opt-in ordered-residual query preparation, not a bespoke new encoder or
  hand-coded semantic parser. Same exact origin and weights for comparisons
  within each state. Multi-pole native fallback is explicitly observable via
  pole count. The intervention changes query preparation, not isolation of
  individual CA3 or cortical writers. No target or answer is passed to the
  generation route. Intentional change from default inference: recovery cap 1,
  release fast adaptation true in both arms, greedy beam=1 / branch=1,
  max two output decisions (one content token + EOS).
- 16 fixed English probe prompts, 11 pair contrasts (4 semantic-equivalent
  variants, 7 meaning-changing variants), 5 matched anchor triplets. Lexical
  color, role assignment with exact BPE bag checked, opposing question, role
  reorder paraphrase, active/passive participant paraphrase, swapped names,
  recipient question, near names (`John` / `Jon`), negation. Fixed one-token
  targets must qualify; no adaptive substitute/reseed. All non-A-training
  prompts are read-only probes; do not describe them as acquired skills.
  Labels are only used by read-only diagnostics (not generation/selection).
- Two repeated same-owner/mode panel sentinels verify exact private geometry,
  decisions and receipt parity. 64 distinct full-vocab free calls + 8 repeats
  and 16 A acquisition/heldout calls. No state is installed. Preserve raw
  decoded responses, denominator, actual ticks, eventless availability.

## Observed layers and metric interpretation

1. BPE sequence equality and multiset overlap, exact ordered IDs; derived
   SDR bag *reference* (sum of actual native token codes after generation,
   never transmitted; same bag should be the same reference). This deliberately
   unordered reference is not claimed to be an actual causal layer.
2. Initial raw prompt vector received by `_prepare_language_query`;
   actual returned prepared query, selected-pole count/indices/resonance;
   actual query passed to first `_language_token_distribution`.
3. Native `out.presented_input` integrating context routes, native L5, first
   observed decoder-visible per-tick zone routing and zonal event flags.
   Zone rows normalized *only* for descriptive total-variation DTW; actual
   sums and active-zone identities preserved. This is not a full dynamical
   trajectory equivalence test or time-shifted causal proof.
4. Actual first SLL `decoder_input(last_features)` only if native Mesh event
   present; validate readout parity against the native 50,257 logits and
   unchanged actual W, all actual Integrated.present subwindows/ticks,
   decoder-visible suffix and native raw EOS/argmax/commit receipts with
   the existing verified full-vocab probe. Eventless features missing, not
   assigned zero or synthetic scores/ranks. Exact owner digest and clocks
   before/after every free call, mode pair, each repeated panel.

Per pair, Euclidean and cosine distance, relative L2 `2||a-b||/(||a||+||b||)`
with zero-norm rules, exact numeric equality, norms and support. Report each
pair and directional denominator, not only pooled medians. Within matched
triplets require the mean-free ordering `d(different) - d(same) > 0` only as
a descriptive contrast (no learned threshold). For different target IDs,
compute observed opposing two-column margins and necessary bound
`min(mA,mB) <= (mA+mB)/2 <= R ||fA-fB||`, with R the max norm of the two
actual frozen columns. No guarantee that the bound is achievable, no claim
about alternative learned weights or full competitor margins. Full-vocab
ranks and margins are separate raw observations. Unavailable data excluded
from distance magnitudes but counted explicitly. No private vectors or
checkpoint content logged.

## Execution and interpretation

```
PYTHONPATH=. python -m unittest discover -s tests -p test_frontier_geometry_contract.py
PYTHONPATH=tests:. python -m tools.probes.frontier_geometry_native --fixture
python -m tools.probes.frontier_geometry_native --assets /disposable/assets
```

Guarded CPU GitHub Actions (3.5 GiB RSS, 180 s fixture / 1500 s full wall
limit, single sequential native job). 32-ID stand-in native seam verifies
observers and exact rollback, not language or real BPE. Actual native CPU
experiment on public tokenizer, no private GPU, master or checkpoint access.
Windows limited-run contract remains unchanged.

If a contrast loses separation before a physical read, prioritize the input
identity/role stage; if only after the actual physical response, investigate
routing/event availability before treating it as sensory collapse. If the
ordered query mode improves geometric distinction but not free behavior,
report both outcomes and do not promote. Repeated state and lexical role
probes are not independent seeds or comprehensive semantics; later work must
validate independently paired environments, native controls and actual
retention before any integration.

## Completed evidence (2026-12-29 client date)

[Verified results, all 11 pair distances in four panels and follow-up gate](RESULTS.md).
[Independent aggregate audit receipt](audit.json). Original successful run: [52398206887](https://github.com/GitMaxer/lane1beta/actions/runs/52398206887). The experiment remained research-only.
