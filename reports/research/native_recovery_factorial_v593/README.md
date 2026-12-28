# V593 — matched native Mesh event-availability vs EOS factorial

Continues V591/V592. Primary hypothesis: the actual native source observations exist, but eventless rollout or early EOS blocks free expression. Literature such as [The fine line between dead neurons and sparsity in binarized spiking neural networks](https://arxiv.org/abs/2201.11915) and [SpikeInit: Training Deep Spiking Neural Networks without Normalization](https://proceedings.mlr.press/v306/shi26ae.html) motivates measuring event availability separately from correctness. This does not claim their gradient methods have been transplanted into Lane 1.

[Diagnostic harness](../../../tools/probes/deep_research/native_recovery_factorial.py) tests existing stock native `mesh_recovery_extra_windows` (0 or 1) × `release_adaptation` (false or true). No new decoder, no threshold hack, no EOS mask or external content. Fixed four arms; initial and final exact full-runtime digest independently checked at each arm, source owner never evaluated or mutated by inference. Arm order rotated across seeds to guard sequence/order effects. Each uses actual existing strict native raw one-beam greedy runner with same six held-out prompts, all 50,257 GPT-2 BPE vocabulary IDs, max four output tokens and no reference tokens in generation. Raw content, correct EOS-completed answers and measured physical clocks are separate from physical event availability. Candidate diagnostic gate requires net event gain, no immediate-EOS regression, no lost completed-correct case, at least one newly completed correct case and paired physical tick ratio ≤ 2.0; this is not a native acceptance/release gate.

Three actual independently trained source owners (seeds 5911,5913,5917; 2×128 Coincidence SLL; both hippocampus and SLL training) reproduce V591 IUPAC source inventory of 10 records per seed, 30 native teacher stores and 135 physical training ticks, 31 actual spiking updates. Evaluator independently restored from each source owner's full logical snapshot before the factorial; all initial and after-arm hashes equal, source hippocampus/RNG and native DHT window unchanged. 72 new real free rollouts, 54/66/60 grouped native physical ticks per policy below; not new independent factual corpora.

| Stock policy (18 cases each) | Physical ticks | Eventful cases | Immediate EOS | Empty outputs | Completed correct |
|---|---:|---:|---:|---:|---:|
| Default, no release/no recovery | 54 | 6 | 6 | 18 | 0 |
| Fast adaptation release only | 54 | 12 | 12 | 18 | 0 |
| Extra recovery window only | 66 | 6 | 6 | 18 | 0 |
| Release + one extra window | 60 | 18 | 18 | 18 | 0 |

**Mechanistically useful negative.** Combination improves actual event availability 6/18 → 18/18 with only 60 vs 54 physical ticks, but every additional usable event emits learned EOS immediately; 0/72 correct, all 72 empty. Extra dwell alone costs +12 ticks and does not increase eventful cases. All nine noncontrol paired panel comparisons vetoed by the stated gate (zero additional complete correct, often immediate EOS regression). Never activate combination as a language quality fix. This separates failure to produce a Mesh event from a learned decoder decision that actively selects EOS. Next test stock bounded recovery during *teacher credit* and measure content-target event availability vs terminal EOS credit, then measure unchanged full-vocabulary free output; no forced content, no EOS suppression.

[Raw paired evidence](summary.json) includes literal output, per-token raw physical/EOS ledger, initial/final digest, per-seed controls, measured ticks and veto reasons. Latest observed main `66bd740a94804974921c4d4e96e6f6cfeeb805ce`: unchanged [STEPGUARD source gate](source_gate.txt), [208 selected tests passed](current_main_pytest.txt) including three paired-report safety tests (negative/positive synthetic result contract, invalid inventory). Real factorial executed on pinned detached branch receiver and current receiver selected targeted tests separately. No native file changes, no G3/full-size/energy claim.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/probes/native_recovery_factorial_v593.py --assets /path/to/gpt2 --out /tmp/593.json
python -m pytest -q tests/test_deep_research_native_recovery_factorial.py
```
