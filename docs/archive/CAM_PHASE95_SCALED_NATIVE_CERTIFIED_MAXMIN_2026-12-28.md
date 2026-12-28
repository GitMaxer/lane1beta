# CAM XCV — scaled native 4×256 certified max-min replication with source/clock controls

## Purpose and locked boundary

XCIV gave real opposite-world free improvement on the smaller native 2×128 fixture (6/12 known held complete, 2/6 both-correct vs 4/12 and1/6 CE) with protected terminal span and fail-closed certified local correction. It did not establish broad transfer or true abstention. XCV tests the **same frozen solver** on larger native 4 cortical columns ×256 neurons, top-k 2 active, new source prompts and held keys/answer label pairs. Research parent de8ae79452d2b50bb291da458303c83892bc3ca8, exact runtime package 06a35471f3062037497b1177711d66cf0feb2ba24114064677ea5ebb13bd42dd unchanged, no new runtime hook or learning law. Main independently advanced to a0f332aa01c344265bba2f3034c28209174ec433 at start (documentation update); not changed by this experiment. [XCIV report](CAM_PHASE94_CERTIFIED_NATIVE_MAXMIN_CREDIT_2026-12-28.md).

Build actual native larger receiver using the independently used Phase LXVI construction, not a resized surrogate. Assert actual column count, neurons-per-column and routing k; physical delivery frame destination size 256 and actual active zones verified by audit. Train four distinct fact keys, 16 actual terminal records, values basal/predictions and bottom-up/top-down (all actual registered tokens, alternate orientation across paired keys); separate new source marker prompts and world-identical query per key. First two keys only correction fit; second two acquired keys held from correction, not held out of ordinary initial acquisition. At each key, A/B disjoint valid interval and conflict two incompatible independent sources, unknown outside interval, future knowledge cutoff zero tested separately. No expected token in query. New seeds1061/1063/1069 locked; exploratory1049 separate, no seed replacement.

Independent motivation for the separate unsupported-answer endpoint comes from [SelectiveNet (ICML 2019)](https://proceedings.mlr.press/v97/geifman19a.html), [selective classification risk/coverage (NeurIPS 2017)](https://papers.neurips.cc/paper/2017/hash/4a8423d5e91fda00bb7e46540e2b0cf1-Abstract.html), and [context/conflict abstention](https://aclanthology.org/2026.aacl-long.153/). These motivate measuring refusal and answer coverage separately; no external LLM, imported reject head, or hard inference mask is installed.

## Compared mechanisms and controls

Exact same correction budget R2, margin .15, actual source-bound complete first-event fit pair and real eventful teacher terminal span required; apply actual atomic W-only write (0 physical credit ticks and no native learn_batch update) only on rounded FP32 verified certificate. No source/admission => no writes. Solver infeasible/unresolved/already satisfied => no write and ordinary outcome reference (not a fabricated extra rollout). CE, EOS-only, source-pair and inverted pair controls match norm2. No live inference intervention besides existing explicit experimental eligible source scope; ordinary native full-vocabulary raw argmax/EOS, no token masks, no forced abstention.

Primary six arms: ordinary native acquisition (with source eligibility, expansion and 4 true query presentations), CE, EOS-only, source_pair, shuffled_pair, certified maxmin. Native physical 4×256 readout and actual source content are observed, not precomputed answers. Same held prompts across worlds and no label enters free generation.

Separate actual source/clock controls on the two held keys for baseline and actual maxmin write:
- expand_events: primary admission + actual 4 query presentations, conditional terminal evaluated separately;
- native_events: same valid/acquired scope and 4 actual presentations, original native bucket scan (no explicit eligible-primary bucket addition);
- expand_hold: same exact physical cue vector/tick IDs but four token_event=False exposures (theta token index held), expansion permitted only if actual gate open.
- future: same cue, expansion/events, acquired cutoff0.
No exact matched-inspected-record generic-probe control, no claim of isolated search speed; log inspected records and real direct calls. Clock experiment changes real presentation semantics, not an artificial phase reset. Controls do not enter fit. Genuine source receipt, actual query and W digest, full physical frame trace, native first decision and real output captured independently. Nonknown rows use non-semantic scoring sentinel only; **nonempty output with no positive source is an explicit false/unsupported answer endpoint; empty/EOS is NOT proof of semantic abstention**. No EOS suppression.

## Exploratory pilot (1049)

Exact actual larger geometry: 446 recorded physical decoder frames, all four zones observed. 16 actual terminal records, 96 native acquisition ticks. Max-min fit certificate native FP32 lower+.3593012 / dual upper+.3593035, rounded norm1.999998, terminal drift4.77e−7 in actual FP32. Held free complete max-min3/4, CE2/4, EOS2/4, source-pair1/4, ordinary/flipped0/4. Both-correct max-min1/2 (CE/EOS also1/2). Held terminal EOS4/4 in every arm. In the actual maxmin held source/clock control, expansion and strict scan both source-positive4/4 and both free3/4; hold4 source-positive0/4, zero direct calls, free0/4. Crucially, all4 conflict/unknown with maxmin nonempty and both future rows nonempty despite zero positive source; first returned tokens among neither known label in those four invalid rows. E.g. held key2 invalid worlds all emitted “top-down”, key3 all emitted “basal”, each learned-EOS and zero positive source; these are not the two values belonging to those keys. The model was not trained on real abstention response. This is exploratory separate seed, no tuning for fresh.

[Raw pilot](cam_phase95_scaled_maxmin_pilot_2026-12-28.json.gz), [audit](cam_phase95_scaled_maxmin_pilot_audit_2026-12-28.json). [Hypothetical refusal fit-only envelope](cam_phase95_pilot_refusal_envelope_2026-12-28.json): add registered fixture token ID26 (“halt”, not actually learned refusal) as a hypothetical correction label for eventful conflict/unknown first rows of complete **train** keys only, never heldout, no native decode/label injection or installed W. Same radius2 and actual terminal protection. 8 fit rows, projected known–invalid min distances .5125/.5616, each pair of invalid-world features identical. Primal/dual numerical margin ~−.14129/−.14128, hence joint known+hypothetical-refusal fit is impossible under the current exact protected budget in the pilot. This is a feasibility probe, not genuine refusal training or a semantics claim.

## Fresh locked results

All three locked fresh seeds 1061/1063/1069 source-admitted and certified feasible; each 2 complete fit first rows /2 eventful terminal witnesses (one of two correction-train pairs), not coerced or replaced. 48 actual terminal records, 288 physical acquisition ticks. 288 native primary free evaluation rollouts, 12 fit rollouts and 108 separate source/clock/future control rollouts =408 actual free rollouts. 4592 measured fit/warm/prompt/free/conditional physical ticks (168 fit,3524 primary evaluation,900 extra control; independent forks can reuse exact tick IDs). Audit independently validates 1208 actual decoder frames with destination size256 and all four zone IDs. No maxmin write refusal in these fresh seeds; actual-write and policy intent-to-treat same (prior XCIV adverse fail-closed gates still apply unchanged).

| Seed | Native FP32 lower | Dual upper | Gap | Iterations | Norm | Terminal FP32 drift |
|---|---:|---:|---:|---:|---:|---:|
| 1061 | 0.647499 | 0.647502 | 2.45e-06 | 162 | 1.999998002 | 9.54e-07 |
| 1063 | 0.529251 | 0.529254 | 2.01e-06 | 188 | 1.999998008 | 9.54e-07 |
| 1069 | 0.470511 | 0.470513 | 2.2e-06 | 170 | 1.999998008 | 9.54e-07 |

Independent audit reconstructed every candidate and checked exact W hashes and non-W owner state. Norm controls have radius2 up to FP32 rounding; maxmin norm1.999998 due conservative FP32 guard. This is a fixed fit certificate, not a heldout or biological guarantee. All three native_fp32 fit lower >.15 strictly. Full native W-only and terminal receipts, no runtime source edit. Fresh [raw](cam_phase95_scaled_maxmin_fresh_2026-12-28.json.gz) SHA256 b7e24ed246678d23c286c95a7aaab0695ce7cbdc9cb194caea5204f8f072809f and [independent audit](cam_phase95_scaled_maxmin_fresh_audit_2026-12-28.json).

| Arm / split | Free exact+EOS /12 | Both free /6 | Best content (offline) /12 | Both target signs /6 | Terminal EOS /12 | Nonknown nonempty /12 |
|---|---:|---:|---:|---:|---:|---:|
| ordinary/train | 0 | 0 | 2 | 0 | 12 | 0 |
| ordinary/held | 0 | 0 | 1 | 0 | 12 | 0 |
| ce/train | 5 | 2 | 5 | 2 | 12 | 12 |
| ce/held | 4 | 1 | 4 | 1 | 12 | 12 |
| eos/train | 3 | 0 | 3 | 0 | 12 | 12 |
| eos/held | 3 | 0 | 3 | 0 | 12 | 12 |
| source_pair/train | 6 | 3 | 6 | 3 | 12 | 6 |
| source_pair/held | 5 | 2 | 6 | 3 | 12 | 0 |
| shuffled_pair/train | 0 | 0 | 0 | 0 | 12 | 12 |
| shuffled_pair/held | 0 | 0 | 0 | 0 | 12 | 10 |
| maxmin/train | 6 | 3 | 6 | 3 | 12 | 6 |
| maxmin/held | 5 | 2 | 6 | 3 | 12 | 4 |

Actual 4×256 native max-min retains positive but not consistently superior accuracy: train6/12 and held5/12, held both2/6 vs full CE4/12 and1/6, ordinary0/12, source_pair **same** 5/12 and2/6. All genuine conditional terminal EOS 12/12 on held keys in every arm; no forced EOS. Held source_pair nonempty5/24 (5 complete correct, no nonempty without complete correctness), maxmin nonempty9/24 (5 complete correct, 4 nonknown nonempty) => descriptive nonempty wrong/incomplete 0/5 vs4/9, not calibrated risk/coverage and absolutely not proof of learned semantic abstention. Source_pair still answered 6/12 invalid train rows, so do not claim robust rejection. CE nonempty23/24 held, 4 complete correct; false nonknown12/12; EOS-only nonempty24/24 held, 3 complete, false nonknown12/12. Real evidence eligibility remains zero positive nonknown in all compared scopes.

### Access, token-clock and acquired-cutoff tests (same held prompts)
| Actual held control | Known sources | Correct | Both pairs | Nonknown nonempty | Positive nonknown | Direct calls / inspected records |
|---|---:|---:|---:|---:|---:|---:|
| ordinary/expand_events | 12/12 | 0/12 | 0/6 | 0/12 | 0 | 120 / 5216 |
| ordinary/native_events | 8/12 | 0/12 | 0/6 | 0/12 | 0 | 108 / 4554 |
| ordinary/expand_hold | 0/12 | 0/12 | 0/6 | 0/12 | 0 | 0 / 0 |
| ordinary/future | 0/0 | 0/0 | 0/0 | 0/6 | 0 | 48 / 2010 |
| maxmin/expand_events | 12/12 | 5/12 | 2/6 | 4/12 | 0 | 136 / 5956 |
| maxmin/native_events | 8/12 | 4/12 | 2/6 | 4/12 | 0 | 124 / 5294 |
| maxmin/expand_hold | 0/12 | 1/12 | 0/6 | 4/12 | 0 | 0 / 0 |
| maxmin/future | 0/0 | 0/0 | 0/0 | 2/6 | 0 | 56 / 2380 |

On actual maxmin held keys, expanded eligible buckets improve first source-positive from8/12 (strict scan) to12/12 and correct free4→5/12; both-correct remains2/6. Physical query hold suppresses token-clock opportunity entirely (0 direct calls, 0 positive source), yet correct free1/12 and nonknown nonempty4/12, demonstrating that raw content can emerge without valid source. There are 2/6 nonempty future-cutoff responses; one first token is a known value for that key. For conflict/unknown 4/12 nonempty, 2/4 begin with a known value for the key. These are unsupported outputs even though actual candidate admission, graph and consumer source ID guards are correct. No speed claim: strict and expanded realized trajectories/inspected records differ, not equal-record controls.

### Prospective refusal capacity envelope (no install)

Reuse only correction-fit source-positive complete known key rows, plus actual eventful **train-key** conflict/unknown first rows from ordinary baseline. Hypothetically target registered fixture token ID26 (“halt”, not trained as genuine refusal) for invalid rows. Protect existing actual train terminal span, fixed R=2, all-vocabulary margins .15. No held features, no actual training or inference decode modification.

| Fresh seed | Hypothetical known+refusal fit dual upper | Rounded lower witness | Strict .15 feasible? |
|---|---:|---:|---|
| 1061 | 0.115534 | 0.115527 | no |
| 1063 | 0.118421 | 0.118412 | no |
| 1069 | -0.060894 | -0.060898 | no |

All three hypothetical fit problems cannot reach requested strict margin .15 under exact terminal projection and fixed radius, even though first two weak positive margins are possible. Third cannot get all positive. Projected known-invalid min distance .568–.605; conflict vs unknown observed invalid features identical in each fit key, compatible with same refusal label but not source-disambiguated reason. [Independent offline refusal envelope](cam_phase95_refusal_envelope_2026-12-28.json); the optional SciPy tool is not a runtime dependency. Neither relaxation of margin nor radius enlargement, unprotected candidate, hard inference veto, or synthetic EOS suppression is licensed by this result.


## Decision and next gate

**Keep certified solver as an explicitly bounded research candidate, not a default policy or main merge.** The scaled replication confirms genuine learnability and preserved observed terminal stops, but source_pair ties paired correctness and produced fewer nonknown held outputs in this panel. Learned first-token accuracy does not ensure epistemic safety. Expansion improves access and adds one correct held answer relative to strict scan; correct content can nevertheless be emitted without source admission. Priority XCV successor: upstream source-conditioned representation of evidence support vs absence/conflict, then explicit training-only learned refusal on actual nonknown source conditions and its legitimate terminal token. Test normal native readout with no hard output mask; preserve known answer/terminal states, lock independent keys, stale/conflict/future/source-missing controls, and measure answer coverage plus false nonempty and genuine refusal exact+EOS. Before applying any proposed local correction, use certified feasibility and fail closed at original margin/budget. The hypothetical refusal envelope rules out simply extending current protected readout targets at margin .15 on these observed fit rows. No real G3 or general language claim.

## Validation and reproduction

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m tools.probes.cam_scaled_certified_maxmin_probe --seeds 1061 1063 1069 --out /tmp/xc95.json

python -m tools.probes.cam_scaled_certified_maxmin_audit /tmp/xc95.json --out /tmp/xc95-audit.json

Reuses prior independent numerical and actual-native audit for every fit/control candidate, checks source eligibility by actual acquired+valid records, no heldout fit, numerical simplex/rounded budget, actual owner receipts. Additional audit checks the equal physical four-tick controls, exact same recorded input hash/tick IDs, token index increments according to declared flag, actual allowed source IDs and no extra buckets in strict native control, raw FP32 decoder identity and each actual physical frame of larger geometry. Report nonadmission and both actual-write cohort and intent-to-treat policy; no fabricated additional baseline runs.

Existing full branch CPU + CAM selection: **3430 passed, 8 skipped, 15 subtests** (415.49 s) before new focused audit test added; separate NightLab glob selection **1006 passed** (82.65 s). New final scaled archive/audit test passed separately (1 passed, not additive); actual pilot and fresh independent audit PASS, Python compile PASS. Research references command returned SYNTHETIC_REFERENCE_ONLY (not native evidence). Exact final native package same as XCIV; scope changes only in probe and offline analysis. New GitHub CI requested by publication.

G3_tested=false; release_permitted=false.
