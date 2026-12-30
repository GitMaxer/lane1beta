# Stage 2 baseline qualification (2026-12-30)

**Global chart experiment / native CPU pilot.** Runtime source: `858850f8f3d4930beabe4bb1ee9ba8b88809bc75`, native package pin `bfe9bdeeaf6550ec7f442672585f58b27d791568a4a3f0ba17ae3dcceeb84673` (238 Python files), runner SHA-256 `fca7cb5fa96bb9dc7750aa2bbecd010143dfae406e57debe325f5a4f3cdfab5a`. Native source used the original Stage 2 adapter in that commit. Subsequent hardening binds the readout receipt to the exact observed state and width, strengthens input validation and duplicate ordering, and preserves the originally measured source. The subsequent Wave 5 composition runner will use the hardened adapter. No new runtime source change after the pilot.

## Global dimensions and synthetic controls

`results_synthetic.json` contains two seed-specific result rows. Per seed: 48 stored identities, 192 group-fit observations, 192 held in-bank queries (64 simple, 128 complex; light and noisy equally represented), 24 OOD queries. Complex pairs deliberately share the exact same base and first four chart coordinates in training, while independently supplied fine observations differ. Simple cases have no fine observations. This design proves a constructed identifiability distinction, not a population-wide retrieval accuracy estimate.

| Method (learned local metric) | Correct / 384 | Wrong | Abstain | 512D calls | OOD wrong / 48 |
|---|---:|---:|---:|---:|---:|
| 64D | 128 | 0 | 256 | 0 | 6 |
| 256D | 128 | 0 | 256 | 0 | 0 |
| 512D | 384 | 0 | 0 | 384 | 0 |
| Adaptive 256→512 | 384 | 0 | 0 | 256 | 0 |

Source: `results_synthetic.json`, `results[].adaptive_metric[mode].regimes`, sums over seeds excluding OOD except final column. **All 256 complex queries were correctly withheld in 64/256D and resolved at 512D**, unlike the Stage 1 vertex-count manipulation. 128 simple queries remained at 256D under the adaptive policy. Same held accuracy with the fixed metric; in one OOD case fixed 256D accepted a wrong candidate and learned metric did not. Learned geometry is not established as better: wall time is much worse with the current Python sidecar calculations (per seed ~.47/.50 s adaptive versus .03/.035 s fixed). No claim of computational speedup. Coarse and fine counts include exhaustive reranking, not an indexed HKB benchmark.

Algebraic coordinate perturbation rank observed 64/256/512 in both seeds. Local 5-anchor adaptive basis learned for all 64 categories on this synthetic data; max inverse error across measured sidecars `4.72e-16`. The global rank does not increase when vertices increase; local geometry is separate. This does not measure acquired native rank.

### Blind reverse readout

64 held groups/4096 hidden base coordinates per seed; ground truth observed only after inference. `results[].blind_feedback`, errors averaged equally over seeds:

| Mode | Mean absolute prediction error | Shuffled extension control | Zero prediction |
|---|---:|---:|---:|
| 256D | 0.32332 | 0.34394 | 0.32707 |
| 512D | 0.23990 | 0.37941 | 0.32707 |

512D reduction vs zero about 26.65%; synthetic generator defines base dependencies on actual fine observations, no held labels enter input. 8192 hidden coordinates yielded **zero edits** of the unknown base (per width); the base hash was unchanged. These are learned proposals, not source-verified facts. No exponential knowledge capacity, universal topology or native intelligence claim.

## Native CPU pilot: stock / semantic / sham

Two seeds 8311/8317, 2×128 disposable Flat owners, one CPU thread, CPU Torch 2.5.1+cpu, full 50,257 GPT-2 BPE vocabulary. Exact source compiler/48 predeclared annotation fit groups per seed, separate from native lessons. Only two task categories plus qualified relation/provenance evidence, not 64 fully acquired categories. A and B lessons are the existing original Wave 3 curriculum, full native spiking trainer, matched owner restore per arm, native free generation separate from training. The pilot intentionally does not activate Wave 5 sequence-conditioned readout, so its negative language result is not a regression comparison with the published Wave 5 outcome.

| Seed | Arm | Native spiking updates / teaching token calls | A complete / 4 | B complete / 8 | B sum of native MESH winners | B applied hint calls / 40 |
|---|---|---:|---:|---:|---:|---:|
| 8311 | stock | 24/24 | 0 | 0 | 1902 | 0 |
| 8311 | semantic | 24/24 | 0 | 0 | 1513 | 30 |
| 8311 | sham | 24/24 | 0 | 0 | 1589 | 30 |
| 8317 | stock | 24/24 | 0 | 0 | 2405 | 0 |
| 8317 | semantic | 23/24 | 0 | 0 | 1037 | 30 |
| 8317 | sham | 22/24 | 0 | 0 | 1408 | 30 |

Source: `results_native_seed8311.json`, `results_native_seed8317.json`, `seed.arms[mode].train_{A,B}.training[].spiking_token_updates`, `.route.physical.token_calls`; `after_A/B.completed_correct`, `.n`, `.route.physical.winner_sum`, `.route.native_resonance_status`. Ten token calls per seed had no qualified hint; no fabricated evidence. Semantic pre-MESH displacement max 0.18398/0.19837 (L2) on the final panel; shuffled control also acts physically. All seven existing branch channels were exercised on each final semantic panel (counts in `after_B.route.branch_channel_calls`), but only D3/D4/D6 are newly attenuated conditional on observed feedback. D1/D2/D5 remain qualified sensory/provenance carriers, D7 still requires its observed per-owner trace. No direct SDR bit forcing or post-MESH logit write. Winner count is a count of physical activity, not knowledge quality.

**Negative result:** all 8/8 final outputs in every arm/seed were exactly `is is is is is`, no learned EOS. The native projector was changed in both training families, but event/weight updates do not establish compositional acquisition. Semantic mode reduced winner counts in these runs; no language improvement or promotion. Sham and semantic used the same branch qualification and normalized cue strength; their differences are a controlled pre-MESH direction intervention, but free continuations remain collapsed. The unrelated existing `response_tokens_trained`/`eos_targets_trained` counters in the spiking-only trainer summarize dendritic batch items, not the native SLL's teaching exposure, so they are not used to infer missing EOS training. Need incremental test on existing phase-conditioned sequence/credit machinery (separate `native_sequence_bridge.py`).

All six arms returned to the exact pre-arm owner hash and stock vs no-grant fallback matched native decision digest, raw text, physical ticks and owner digest. The aggregate preserves all literal short synthetic free outputs and no per-tick physiology. Full original 52-row JSONL SHA-256 `88b6f1b0c256bd4dbed1e81bac8e6006f91d68a34fe2a191b47990ec00447009` preserved as a private compressed checkpoint, not published directly. See `analyze_native.py` for reduction and completeness gate.

## Regression

`tests.log`: 33/33 CPU unittest checks (10 Stage 2, 12 Stage 1, 11 upstream SYNARCH), including exact owner scope, default-off, silent/no-grant, source-bound feedback, category/mask/framing, learned sidecar inverse and live UKC/Atlas mismatched identity plus revision conflict. The original Stage 2 source was published before finishing native runs; this commit adds the hardening and completed baseline evidence. No release authorization.
