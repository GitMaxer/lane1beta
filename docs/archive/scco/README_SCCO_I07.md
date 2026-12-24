# Ziwago SCCO I-07 — Functional Structural Intelligence

Experimental opt-in SEM receptor qualification; no host action or decoder switch. I-06 remains the default. This release distinguishes restored transmission, controlled temporal prediction and natural-language prediction. Only two existing package modules change: `adaptive_runtime.py` and `memory_checkpoint.py`. No host physiology, corpus tokenizer, trained weights or production decoder are changed.

## Implementation

`AdaptiveConfig.sem_release_power` defaults to 1.0; accepted finite numeric range [0.25, 1.0]. In SEM only, store the receptor-qualified release `r**gamma` at event time and apply the same map to the later event. Pair qualification is `(r_old*r_now)**gamma * exp(-gap/(2*window))`, with the existing minimum 0.18, accumulation, threshold, refractory state and bounded growth. This affects both candidate support and recall; it is not a new local learning rule or a learned receptor parameter. BSSC gets the original host actuation; in the tested feedforward-only wiring, its base output is exactly unchanged. Zero release gives zero new pair drive, not a universal immediate reset of residual membrane state. The map can increase false associations as well as useful ones; it should not be used to circumvent metabolic suppression in an active organism. The finite lower bound on the exponent is an engineering choice, not a biological claim.

The default identity excludes the new default-valued field to preserve previous checkpoint fingerprints and runtime graph identities. Nondefault configurations include it in the identity. New exports store the parameter; the existing replay parser loads it. Historical traces lacking it use 1.0. Cold graph persistence still does not restore TDR or pending REC. Compatibility with arbitrary host checkpoints is not claimed.

## Pilot (previous I-06 traces)

Three calibrated streams, 48 training and 36 test windows each; 12 ticks/token. Same 52 base ports and gain 3.0 feedforward graph, 8 SEM I + 4 SEM II ports; candidate limit 512, predictive selection, 2048 sketch bins. Compare powers 1, .5, .25. SEM training events 151/251/310, held-out events 0/2/163. Temporal next-token accuracy 20.37/19.44/20.37%. Choose .25 for transmission on this pilot, not for highest language accuracy. These are previously examined contexts; not independent validation.

## Independent corpus windows and live capture

`prepare_corpus_07.py` reads supplied archive and hash-verifies BPE assets against I-05. Same six target classes (` the`, ` of`, ` and`, ` to`, ` in`, ` that`), but 108 new documents/windows from TinyStories and UD EWT, excluding prior I-05 document hashes and triples. Hash-based train/test split, exact-text deduplication (not semantic deduplication), 60 train / 48 test, balanced within source/class. Seeded selection and presentation. No corpus text copied; IDs and document hashes included. Seed 811, 919, 1013; fresh CPU hosts 3x64, I-06 opt-in calibration, host learning disabled, no resets between windows. 3,888 physical ticks per host, 11,664 total. `capture_07.py` uses actual BPE/VSA encoder and integrated physiology. Recorded source spikes, original mesh output, host chemistry, consecutive ticks. Offline SEM learning uses the continuous training stream including actual future tokens only after their presentation. All structural growth is frozen at the test boundary; no feedback or target labels are used for graph learning. Exact base output identity checked against fixed 52-port BSSC for every frame; final graph digest equals pre-test digest. The old 1.0 and .25 conditions use identical base wiring but may acquire different SEM graphs.

Next-token prediction: features are ONLY the 24 prefix ticks, before the third token is presented. Current-token recognition is separately scored on the 12 target ticks. Independent existing temporal extractor/linear head per condition; training-only scaling; no output fusion. Test-only SEM masking uses the same fitted head (not retraining). Added train-only three-fold L2 selection for prefix prediction, grid [.001,.01,.1,1,10], all configurations select 10. Fold-specific scaling. Unsupervised graph history is shared within the training partition, so this is not a fully nested representation-training CV. Count-model control uses prefix pair or last prefix token with add-one smoothing; no held-out labels. Uniform chance for this artificially balanced six-class task is 16.67%, uniform NLL log(6) = 1.79176. This is not a general 50,257-token language model; each target is known to be one of six choices. Test windows are few and repeated across host seeds; no independent 144-document claim.

| Temporal diagnostic | Recognition | Next-token | Train-only L2 selection (next-token) |
|---|---:|---:|---:|
| Zone binary spikes | 77.08% | 18.75% | 20.83% |
| Original mesh | 67.36% | 13.89% | 13.19% |
| Fixed BSSC, 52 base ports | 64.58% | 13.89% | 13.19% |
| SEM power 1.0 | 63.19% | 14.58% | 13.89% |
| SEM power 0.25 | 62.50% | 11.81% | 12.50% |

Lexical backed-off count model: 20.83%. SEM power .25 produces 65 held-out SEM events (51 in prefixes) versus zero for old SEM; 32 acquired contacts across three hosts versus 28. Same-head SEM masking yields 12.50% prefix accuracy with unregularized fitting, versus 11.81% with SEM. Thus restoring transmission does NOT establish language usefulness. With strong regularization, test NLL approaches the uniform predictor, suggesting severe data/readout limitations, not a proof of inherent lack of expressivity. No production transition. Selection remains predictive frequency-based, not task-reward-qualified.

## Controlled future-event experiment

`run_motif_07.py`: five permutations of 6 sensory IDs, two possible ordered prefixes A→C or B→C; subsequent target U/V occurs only after prediction frame and 7 idle ticks. 80 unsupervised growth episodes, 48 frozen decoder-training episodes, 60 held-out episodes per condition; test gaps 1/2/3 vs training gap 2. Chemistry mapping uses ATP .8, ADO .25 in both zones (fixed simulated chemistry, not a physiological host). 6 base ports, 2 SEM I slots, 2 unused SEM II slots; hierarchy disabled; gain 3.0; stable slots. 15 runs, 50,739 model ticks. Final common C base frame is exactly identical across examples. New SEM reaches 300/300 correct with two acquired associations per seed; old SEM and no-TDR controls 150/300. A fixed full-prefix base-count readout reaches 300/300 in EVERY mode. The causal contribution is a representation of earlier events in one current frame, not general predictive superiority over full temporal access. No real host action or language REC integration. No end-to-end reward learning in this release.

## Running

From the release root (CPU, existing environment dependencies):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python prepare_corpus_07.py /path/to/ziwago_parallel_research_corpus_only.zip --assets /path/to/extracted/tokenizer
python capture_07.py --assets /path/to/extracted/tokenizer
python run_functional_07.py --pattern 'continuous07_*.npz' --powers 1 .25 --output functional_07.json
python run_motif_07.py
python summarize_07.py
```

The supplied I-06 and I-07 NPZ files allow offline replay without the host or corpus. `run_functional_07.py` with default arguments regenerates pilot analysis (additional masking/hash fields compared with original pilot record). The capture script expects existing vocab/merges files; extract the tokenizer directory from supplied ZIP first. No GPU or large checkpoint required. Tests use the inherited PyArrow-missing placeholder only for reduced-host diagnostics; do not install it as production support.

## Opt-in shadow use

```python
from ziwago.scco import ShadowSession, AdaptiveConfig
from ziwago.scco.core import Edge
p = core.moe_cortex.neurons_per_column
z = core.moe_cortex.n_columns
cfg = AdaptiveConfig(level1=p//8, level2=p//16, candidate_limit=512,
                     selection='predictive', sketch_bins=2048,
                     sem_release_power=.25)
width = p-cfg.level1-cfg.level2
edges = [Edge(i*p+j, j, 3.0) for i in range(z) for j in range(width)]
shadow = ShadowSession(core, capacity=256, capture_inputs=True,
                       adaptive=cfg, edges=edges)
# Existing core.step(..., scco_shadow=shadow) observes committed ticks.
```

Only for a diagnostic branch; gain 3 and power .25 were evaluated on small hosts. The actual host-parity test compares 80 paired ticks with and without this observer, including training/NREM, and checks exact replay. 66 regression tests passed. Before attaching to larger trained hosts, validate physiological transmission, stable memory, and task-qualified structural selection. Do not enable SCCO as the authoritative language decoder based on this study.

## Next priorities

1. Train on substantially larger document-disjoint samples and evaluate next-token likelihood against count and regularized temporal baselines, with full-vocabulary or explicitly defined candidate-set tasks.
2. Add causal contribution estimates from confirmed prediction outcomes to candidate consolidation, rather than only local pair statistics. Keep action receipts and actual-vs-imagined outcomes distinct; no target leakage.
3. Evaluate predictive memory over longer temporal dependencies and variable delays with matched history and resource budgets. Learn receptor sensitivity under bounded physiology instead of fixed exponent.
4. Only then integrate host REC and a production single temporal decoder, while retaining shadow controls and transactional rollback.
