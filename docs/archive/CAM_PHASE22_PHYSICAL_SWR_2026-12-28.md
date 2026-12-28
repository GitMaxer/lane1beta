# CAM Phase XXII — Attested replay through the actual physiological NREM path

**Status:** disposable native integration challenge, not G3/release acceptance. Base Phase XXI `b154c59121b078914c11ced091f4d3063bc73285`. The branch's normal unscoped SWR policy remains legacy, not silently changed. The new explicit research scope only admits an exact pinned receiver.

## Research correspondence and hypothesis
Phase XXI demonstrated attested query addresses and real replay *on a cloned hippocampus*; no full Flat sleep or cortical writer. Phase XXII tests an explicitly conditioned actual physiological route. Native NREM checks zonal adenosine and ACh and the native language writer remains connected. In vivo evidence motivates precise coordination rather than treating an isolated CA3 matrix write as sleep:
- [Maingret et al., Nature Neuroscience (2016)](https://www.nature.com/articles/nn.4304): causal timed hippocampal/cortical coupling and later recall.
- [Geva-Sagiv et al., Nature Neuroscience (2023)](https://www.nature.com/articles/s41593-023-01324-5): synchronized stimulation and improved human consolidation.
- [Sleep microstructure organizes memory replay, Nature (2024)](https://www.nature.com/articles/s41586-024-08340-w): distinct non-REM substates segregate previous and new experiences; relevant for future matched-cohort scheduling, not evidence that Ziwago has such substates.
- [Spindle-locked ripples, Nature Communications (2024)](https://www.nature.com/articles/s41467-024-49572-8): human ripple/spindle timing and reactivation.
- [Large sharp-wave ripples, Neuron (2025)](https://pubmed.ncbi.nlm.nih.gov/41205608/): coordinated CA1/PFC reactivation and causal boosting; no amplitude or spindle measurements are implemented here.
- [Mattar & Daw (2018)](https://www.nature.com/articles/s41593-018-0232-z): replay priority as expected utility. The existing CAM utility is a resident mismatch proxy, not a measured expected behavioral gain.

Hypothesis: given the same physiological admission and resident episode bank, attested chain selection enables actual sequence and cortical writes without inventing adjacency. It need not improve language or full sleep retention.

## Mechanism
`physical_swr_trial` checks exact wrapper/Core/Life/DualHippocampus/physical callback identity, CPU/bounded bank, source and snapshot digest, awake origin and enabled learning. `physical_swr_call_if_scoped` only runs after the normal joint gate, during an actual physical NREM callback, never at the request boundary. It verifies sample time, chemistry, owner, bank and permits one scoped SWR in the trial. It passes native `transition_policy=provenance_only` and the existing Phase XIX selector when selected. The unscoped path passes no extra arguments. No direct sleep call on a clone or fake ticks, logits, sequence edge, or cortical write.

For admitted observed local Ado and ACh:
```
gate = (mean(zone_ado) >= 0.35) and (ACh <= 0.40)
eligible(a,b) = source & trajectory identity, step adjacency, predecessor tick
W_CA3seq <- clamp(W_CA3seq + 0.03 * offdiag(y x^T / max(1,sum(y))), -1, 1)
```
Reverse traversal preserves earlier→later update orientation. Native language SWR writer applies actual apical replay using stored, valid target payloads and native decaying gains; no target is supplied to selector. F1 uses clean resident CA3 address prediction only; no unseen generalization is implied.

## Experimental design

Three independent tiny CPU seeds (17,31,53). Each reuses the explicit Phase XXI eight-presentation manifest, two interleaved trajectories; all 24 actual terminal stores attested (18 resident valid edges). 54 training ticks/14 token updates per seed. Each six-arm trial restores exact posttraining state. Every arm runs **64 actual Life ticks** through real ZiwagoOrganism.sleep_cycle; no REM or awake claim. Unconditioned baseline and scoped closed-gate controls use actual posttraining chemistry. The four challenge arms share explicitly set initial Ado=0.7, process_s/global Ado=0.6, ACh=0.41; request boundary is closed (ACh>0.4). Chemistry advances normally and opens both gates at physical tick 5 after request (no manual callbacks). This is a physiological challenge, **not spontaneous sleep**. Same initial snapshots across challenged arms and same native RNG; changed selector only. Bank unchanged throughout, source rounded update checked independently against actual selected indices. Actual global clock and chemistry clock each advance 64 ticks. Six unconditioned arms remain gate closed. 3x4=12 conditioned SWR calls actually admitted.

| Arm | Actual replayed episodes | Proven transitions | Actual apical updates | Mean resident F1 after |
|---|---:|---:|---:|---:|
| Unconditioned | 0 | 0 | 0 | .569021 |
| Unconditioned scoped | 0 | 0 | 0 | .569021 |
| Legacy (default) | 12 | 0 | 27 | .577913 |
| Native strict | 12 | 0 | 27 | .569021 |
| Chronological | 12 | 9 | 27 | .575061 |
| Utility | 12 | 9 | 27 | .575061 |

1152 actual NREM ticks total; 48 actual valid language episodes seen and written; 108 actual apical local updates. 9 unsupported legacy sequence transitions occurred on this interleaved fixture, versus no unsupported transitions for explicit strict arms. Chronological and utility each execute 9 attested updates unlike native strict's zero, with slightly greater resident F1 (+.006040 vs strict) but below legacy's +.008892 from unverified links. **0/18 exact resident predictions in every arm.** Utility gives no additional effect after one window per bout; no superiority claim. In all four matched challenge arms mean zonal ATP delta is -0.004359; unconditioned delta -0.011071 in a different initial physiology, not an energy-efficiency comparison. Same measured ATP across challenged arms is not proof of computational cost equality. Native apical matrix norm change is ~0.02147 legacy/strict and ~0.02026 chronology/utility; equal actual write event count, different episodes. No awake post-sleep retention, REM, G3, full speech or resource savings measured.

## Default regression
A separately archived exact parent runtime ran the same unscoped fixture probe in legacy and unconditioned arms. All six comparisons match every recorded field except process-local whole-owner snapshot SHA; this includes native bank digest, full sleep report, physics, weight norm deltas, edge scores and exact sequence update. Within each owner exact complete snapshot restoration was verified. The standalone audit recomputes chronological links from observed payloads, physical clock and counters, and compares parent receipts.

- Current raw: `cam_phase22_physical_swr_2026-12-28.json`
- Exact parent raw: `cam_phase22_parent_swr_2026-12-28.json`
- Audit: `cam_phase22_physical_swr_audit_2026-12-28.json`
- Runtime source SHA256: `d880456457d627caed840f8eacc62d759e0990c4d6d54ed0ab69583f4f892c96`
- Reproduce: `python -m tools.probes.cam_native_phase22 --out /tmp/phase22.json`; `python -m tools.probes.cam_phase22_audit --current /tmp/phase22.json --parent <archived-parent-json> --out /tmp/phase22-audit.json`.
- Tests: see local gate receipt below (to be recorded after completion).

## Next acceptance
Actual completed sleep, NREM→REM→awake; compare independent exact wake-generation outcomes before/after, not test while asleep or edit phase clock. Quantify resource trajectories and event-level budget accounting. Future cohort-separated replay priorities based on actual new/old residence rather than guessed episode age.

## Local gate receipt
- CPU contract suite + all CAM tests: **3245 passed, 8 skipped, 15 subtests passed**, 251.99 s.
- NightLab/native generation seam: **1007 passed**, 75.81 s. Counts overlap; not additive.
- Raw SHA256: current `0e4a08ad5b2a060aa99f0477ce9e318b789079061cb56c162a7d689c69ac1b25`; parent `c2ad463fc4860e53ae1b074b78b7c1d48776ece44dd63c4253c7772217d09b60`; audit `e72489228426362e1140fbd60677f822231e9f2dbe719a989a9d2c6954002620`.
