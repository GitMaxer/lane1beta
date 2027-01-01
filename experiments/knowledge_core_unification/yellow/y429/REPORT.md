# Y429 · Trained CA3 collision / HKB resonance / full-vocabulary native speech

**Decision: research-only, no native default or production release.** Real learned speech was obtained after the first stock lesson, but the same source and a second source failed after the next lesson. A post-CA3 HKB Field preserved source identity in basal conductance and analog dendritic values when native CA3 outputs were byte-identical; it did not preserve it through spikes/Mesh. Equal-dose sham did the same. Neither this sidecar nor the bounded local comparator restored speech or retention.

## Protocol

Fresh owner `27511`, 2×128 columns, native `Flat` coincidence speech. GPT-2 assets pinned SHA256 (`vocab` 196139…6783; `merges` 1ce166…626dc5); 50,257 registered IDs and actual production raw greedy argmax, no vocabulary mask, forced token, release adaptation, recovery extension or artificial EOS. User-independent toy HKB world has distinct source-owned current fields; exact `QualifiedPacket` revalidated at preparation tick and cleanup. Two source identities selected prospectively, lexical teachers sampled independently of HKB values before training (`held-1`→`marble`, `held-6`→`copper`). The source ID is explicit, not parsed by an established resolver. Only recovered numeric Field values enter the sidecar, no target IDs, no answer, no source key inside drive.

Stock native A teaching, followed by B teaching of different source. Both use separate training/rephrased read templates, two repetitions, `spiking, hippocampus, dendritic`. Read all seven arms from precisely the same trained source-state/RNG snapshot per phase. A evaluates old source, B evaluates old and new. New source was not tested before B, so **no acquisition baseline for B**; B failed final retrieval. One owner, one lesson per phase, one held rephrase; positive claims require independent seeds/source families.

Arms: stock; pre (configured L1 perturbation directly before native cleanup); post (existing `role_vsa_basal_drive` after dendrite tree); both (half configured budget at each seam); sham (within-zone roll preserving per-zone mass/multiset); post_comp and sham_comp (existing Y395 disposable local exact count comparator, target64 cells per zone, native tonic current bounded by stock implementation). Frozen g `[1,1]` throughout. No adaptive g claim. Post/sham apply only during production query preparation (including motor preparation), not language-generating ticks. Native CA3 apical route unchanged. `functools.wraps` preserves original signatures for evaluation guard; class-scoped hooks are restricted to the single disposable owner and removed at end. The strict production evaluator verifies natural raw decision receipts and rollback; adapter independently checks actual prep clocks, current HKB proof, runtime state digest and all three RNGs. It never mutates native weights during inference.

Pre L1 and post inserted pre-A1 AMPA are **not identical physical units**. Same-seam post/sham are matched per route/tick as tested; both halves budget but not physical equality across seams. Comparator may change tonic current if feasible; report its actual additional L1 separately. No forced spikes when exact comparator refuses.

## Real results (`panel_ab.json`, `audit_ab.json`)

| Stage | Native training ticks | Actual CA3 poles | Native generation reads | Correct complete answer + natural EOS | Immediate learned EOS (empty) | Real generation ticks (including prep) |
|---|---:|---:|---:|---:|---:|---:|
| A | 20 | 1 | 7 | 7 | 0 | 70 |
| AB, old + new | 20 | 1 | 14 | 0 | 14 | 84 |
| Total | 40 | — | 21 | 7 | 14 | 154 |

**194 actual physical ticks** (40 training +154 inference). All 21 complete production evaluations verified raw-rollout receipts and registered full vocabulary, exact runtime/RNG rollback. A spiking-readout applied delta norm 1.203957, B1.326044; two response and two EOS targets trained per phase. A old source `marble` correctly expressed for all seven arms. After B, both old/new produce immediate learned EOS, so EOS by itself is not a successful response. No acquisition/retention improvement is established. Earlier initial retry A-only is an independent repeated smoke of same seed (20 train+50 inference), not included in 194. First engineering attempt before wrapper signature preservation was cleanly refused by evaluation guard; its nonverified failed run is excluded.

After B, stored HKB packet digests differ (`e97f001ebd…` vs `23f9478907…`), yet both sources produce identical actual CA3 pole0 and complete cleanup-vector SHA `8b9a316372…` under all seven arms. The subsequent rolled motor input is also identical. Comparing two actual preparation ticks for old versus new sources:

| Arm | Basal bytes distinct | Analog v_d distinct | Pyramidal spike bytes distinct | Mesh activity bytes distinct |
|---|---:|---:|---:|---:|
| stock | 0/2 | 0/2 | 0/2 | 0/2 |
| pre | 0/2 | 0/2 | 0/2 | 0/2 |
| post | 2/2 | 2/2 | 0/2 | 0/2 |
| both | 2/2 | 2/2 | 0/2 | 0/2 |
| sham | 2/2 | 2/2 | 0/2 | 0/2 |
| post_comp | 2/2 | 2/2 | 0/2 | 0/2 |
| sham_comp | 2/2 | 2/2 | 0/2 | 0/2 |

All 42 actual query-prep ticks have zero current Mesh events and zero pyramidal spikes. Unlike Y427 fresh-owner saturation, this trained state is silent preparation, despite eligible neurons. Post/sham matched inserted AMPA mass and active routes in all six source-stage paired comparisons including comparator counterparts. The full HKB sidecar geometry is distinct **before** the spike boundary but not proven physically readable beyond it. Sham is equally distinctive at this analog boundary.

Comparator: 24/24 calls return exact `count_bound` under native guard with target64 and cap6; tonic L1=0. Existing eligibility is 90/128 after A and121/93 after B across zones/ticks; nonzero eligibility is insufficient for reaching target count within bounded current. Post/sham comparator has no effective added actuator when refused. No change to guards or native physiology. Full per-attempt gap extrema, slope extrema, refractory bytes, inserted drive, basal/dendritic/spike/Mesh bytes and ATP/ADO are in actual receipt.

## Follow-up gates

1. Neutral, source-free anchor calibration of achievable local counts before held observations: compute eligible/can_on bounds and exact fixed-current feasibility. Only commit a prespecified operating interval if feasible; never tune to observed held answer. Compare count/dose distributions and matched total cost rather than claiming generic firing benefit.
2. Compare true dendritic-tree temporal interface (Y431) to after-tree Y429 at equal insertion seam and separately clock-matched windows. Cannot treat branch analog forensic recovery as speech.
3. Partition post-lesson state drift, CA3 pole collision and SLL interference using exact frozen-state swaps and complete natural-language output controls. Preserve old knowledge, do not reset physiology merely to improve an accuracy metric. No language training claim until independent held native old/new answers and controls pass.

## Reproduction

Run in repository root with Torch2.9.1 CPU, one thread per owner and original GPT-2 assets. `panel.py` originally recorded `head=3f647c…` as reference checkout; last observed checkout before AB launch `a6985ece…` differed only by Y424 documentation/receipts, no native source. Subsequent checkout changes before final receipt likewise add experiment files/workflows, not dependencies used in this experiment. This is a fixed source-baseline reference, not a hard runtime git lock. Use source baseline plus this package.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
P=experiments.knowledge_core_unification.yellow.y429
python -m "$P.panel" --assets "$PWD" --out /tmp/y429.json --seed 27511 --phase AB --arms stock pre post both sham post_comp sham_comp
python -m "$P.audit" /tmp/y429.json --out /tmp/y429-audit.json
python -m unittest -v "$P.test_audit"
```

Audit independently checks actual receipt hashes, physical route clocks, pyramidal-vs-zone spikes, inserted conductance totals, actual event-source counts, native observed rollout verification and vocabulary, known source-state and RNG parity, source distinction by lane, same-seam dose. **3/3 tests passed**, including corrupt digest / clock / dose / current-event / vocabulary refusal. Full file `panel_ab.json` is required by receipt audit fixture.

Exact AB raw receipt SHA256: `0e52ebadd5522778b20b8a7a47c0aa8f0bfbaeff692b4e23da55c3066993a5ed`. The large raw capture is local, not bundled; run `Y429_RAW_ARCHIVE=/path/to/panel_ab.json python -m unittest -v experiments.knowledge_core_unification.yellow.y429.test_audit`. Tests explicitly skip without the exact raw archive.
