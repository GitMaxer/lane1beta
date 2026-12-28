# Wave63B — Native Codec-Aware Residual Qualification

Research / diagnostic only; Stage A physical post-contact results are preserved in [Wave63A](WAVE63_CODEC_AWARE_RESIDUAL_AND_CONTACT_SPECIALIZATION.md). New opt-in `compare_codec_qualification=True` selects three matched native teacher arms, observe, agreement-gated, and agreement-gated with codec qualification. Stage A and Wave62 flags remain independently selectable.

## Predeclared test

- At the real Flat temporal input boundary, derive all dose candidates from the same pre-forward mesh inputs and the same past-only agreement-qualified residual. Use the actual host deterministic TTFS codec on isolated copies, including normal decode/normalization. Do not query targets, scores, future activity, plastic weights or generate an extra native forward. Compare passive and candidate raster hashes and decoded input hashes before real transmission.
- The qualified mode chooses the smallest distinct dose on the fixed 1/4, 1/2, 1 grid. A candidate is admitted only if both spike raster and decoded cue differ; otherwise the original passive cue is transmitted. The audit mode retains the original Wave62 agreement dose. No dose may exceed the original agreement gate. Non-normal temporal mode is rejected in the experiment.
- Match the actual transmitted raster and exact presented input to the selected preview, then attach real eligibility and native teacher update receipts, retaining their physical clock. The same-history counterfactual is only a comparison at the input boundary; later histories may diverge, and code distinction does not imply useful learning.
- For each initialization seed pair 19/20 and 29/30, four cases in two independent training families, six protected cases, two acquisition rounds and three matched teacher arms, six 8-tick natural sleep/awake cycles with unchanged Wave63A replay policies as an independent control. 608 experimental ticks, 0.20 L1 cap. Compare actual free recall at training and after awake hold, physical eligibility, small doses and code-null counts. No master/checkpoint promotion; exact rollback.

CI: `.github/workflows/wave63b.yml` runs the real native kernel contracts and both matched fixtures. Both matched native jobs passed.

## Measured native results — 2026-12-29

Source [f98d224f69ae60622132cecb49681a9cab417305](https://github.com/GitMaxer/lane1beta/commit/f98d224f69ae60622132cecb49681a9cab417305), [run 52410559568](https://github.com/GitMaxer/lane1beta/actions/runs/52410559568), both jobs success, 25 kernel/contract tests + 1 matched fixture per seed (157.25/213.90 s). Artifact ZIP SHA-256 verified: primary 18099100463 `acddee49902918d97a64b72c788fcc44427b74bc33ee9a7791d83786b4c6e1c8`; replication 18097453193 `3b1f6315aa8719a861d2c1b98bab85974294879bb9f10fed85175f06e3e09ee2`. 608 physical experimental ticks each, 7668/8624 evaluation ticks, exact rollback, 16 sealed bank addresses each. All 96 actual teacher raster/input hash receipts matched preview. Paths below under `arms.fixed.codec_qualification.experiment.learning_arms`.

| Seed | Teacher | Applied distinct / code-null | All-grid codec abstentions | Alpha sum | Scored applied / credited ticks | Immediate → awake retained exact |
|---|---|---:|---:|---:|---:|---:|
| 19/20 | Observe | 0 / 0 | 0 | 0 | 0 / 0 | 3/4 → 2/4 |
| 19/20 | Agreement | 9 / 1 | 0 | 0.523291608702 | 9 / 18 | 1/4 → 1/4 |
| 19/20 | Codec qualified | 10 / 0 | 1 | 0.154656906391 | 10 / 20 | 3/4 → 2/4 |
| 29/30 | Observe | 0 / 0 | 0 | 0 | 0 / 0 | 2/4 → 2/4 |
| 29/30 | Agreement | 8 / 4 | 0 | 0.833134568839 | 11 / 22 | 2/4 → 2/4 |
| 29/30 | Codec qualified | 7 / 0 | 5 | 0.214957313545 | 7 / 14 | 2/4 → 2/4 |

`codec_summary`, `residual_dose`, `training.counts`, `trained.panels.residual_observe`, `awake_hold.final_residual.panels.residual_observe`. Qualified dose sum decreases 70.45% / 74.20%; 8 quarter / 0 half / 2 full doses primary, 4 quarter / 2 half / 1 full replication. Sum of changed neuron counts per applied position 66 → 17, 88 → 21. Across both seeds 17/22 agreement interventions physically distinct, 17/17 qualified interventions physically distinct, six all-grid abstentions in qualified histories. First primary dose 0.0024079 had zero raster/decoded difference in agreement and all three preview trials; qualified returned the passive signal. First replication allowed 0.214733, 14 changed neurons; qualified used one-quarter (0.053683), five changed neurons at the same initial prefix. Later arm histories diverge; do not identify per-position effects of independent histories as the same-history counterfactual. Native scored physical eligibility ticks 30 → 32 in both seeds (all positions), but scored applied ticks differ with abstention. Both qualified arms match the passive arm's free recall, not outperform it; improvement over agreement only on primary. No protected correct cases (0/6 at both training/retention stages in both seeds), no demonstrated generalization gain or release.

Actual raw responses, ordered train case prefixes `2c5cb9, e7a983, 2ec9a9, 7ff277` (complete identifiers, expected token IDs and all responses are in each artifact):
- Primary agreement immediate and retained: ["Agent..","Person 2.","Agent..","Person.."]. Codec immediate: ["Agent.","Person 2.","Agent 3.","Person 4."]; retained: ["Agent..","Person 2.","Agent..","Person 4."].
- Replication agreement and codec immediate: ["Agent..","Person 2.","Agent..","Person 4."]; both retained: ["Agent.","Person 2.","Agent..","Person 4."].
- Primary codec protected immediate ["","","Person 4.","Person","","Agent.."]; retained ["","","Person 4.","Person..",".","Agent.."]. Replication codec protected immediate [".",".","Person..","Person..","Person..","Agent.."]; retained [".",".","Person.","Person..","Person..","Agent.."]. Same protected order as native panel; all incorrect.

Conclude that the native codec gate eliminates ineffective nominal interventions, reduces analogue perturbation and preserves passive recall on these two small fixtures. It does not prove a useful learned residual or higher generalization. Wave64 tests replay capacity independently using the unchanged Wave62 teacher.
