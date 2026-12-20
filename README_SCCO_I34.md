# E[ ] × Ziwago SCCO I-34 — Consequence-Guided Structural Genesis

## Scope and epistemic distinction

I-34 implements a diagnostic acquisition bank that selects temporal order relations by their association with observed task outcomes rather than by activity counts alone. This is a continuation of E[ ] × SCCO I-32–33: external evidence must remain separate from internal hypotheses; functional significance is not weight magnitude or event frequency. **The external outcome here is a supervised synthetic task label delivered by a trusted driver after commit, not a reward caused by an action.** The experiment does not yet establish causal-generative knowledge, native synaptic morphogenesis, autonomous active sensing or language competence. No existing production module was changed.

## Implementation

`ziwago/scco/consequence_genesis.py`: ConsequenceGenesis uses one contiguous external clock, last event timestamp and release per source, a 96-tick horizon and a chemical product threshold of 0.18. For candidate pair (a,b), the signed state is sign(last_b−last_a), or zero if unsupported/tied. `commit(episode)` snapshots the current state before the outcome; `resolve(Outcome(episode,tick,label))` checks matching episode, monotonic chronology and binary label. It allows only one outstanding receipt, at most 128 by default. This is a typed trusted-driver boundary, not a cryptographic guarantee of origin. The driver supplies episode boundaries and logical outcome time; no target label is supplied to `step` or `commit`. No extra physical tick is executed to deliver the label.

During acquisition all width*(width−1)/2 candidate pairs are represented in dense arrays (18,336 at width 192). The two interleaved partitions (even/odd receipts) accumulate class-conditional sums and direction counts. Both directions must occur at least three times overall, both classes at least twice in each partition; the contrasts between class means must have the same sign in both partitions. Score = minimum absolute contrast across partitions; minimum score 0.15; ties resolved deterministically. At freeze select up to six pairs, release dense candidate arrays. This is a heuristic association score, not a probability, causal strength or calibrated uncertainty. Partitions are not independent physical trajectories. Frozen execution uses I-33 compact order graph with original width and 12 padded binary ports. Relations are binary order states, not newly generated LIF spikes. Native learning and topology remain unchanged.

## Experiment protocol

- Controlled streams: 5 seeds, 200 episodes each; grow 80, fit 40, validation 20, test 60. Target is order of source 0 and 1, common marker and frequent independently sampled distractors. Training gaps 2/10; test gaps 20/36/60. Separate negative control with 5 seeds, fresh RNG sequences and independent random labels; no learnable target by construction.
- Physical streams: reduced CPU Ziwago 3×64, new seeds 9901/10007, historical I-33 seeds 9701/9803. 72 episodes per organism: grow 20, fit 20, validation 8, test 24. Immediate and sleep branch share pre-test history; same graph and fixed diagnostic head used on both. Sleep branches naturally woke after 3000 model ticks. All 192 test presentations in both branches recorded awake by the existing I-25 presentation-level phase check. These are matched presentations, not 192 independent stimuli. 17,472 newly executed physical ticks (22,104 archived frames including duplicated prefixes). 72,024 controlled ticks across signal and null runs.
- Controls: frequency over all ticks (I-25 OrderBank), receipt-time frequency and random graph (truncated to guided graph size), permuted growth outcomes (same six-pair cap, not forced equal cardinality), recency baseline. All graph heads have 12 padded order ports; combined heads also contain the same recency features. Each arm gets its own fitted diagnostic head on the separate fit partition, then frozen; this is not a second production decoder. Six-pair cap is equal; actual graph sizes can differ. The strict arm can have zero pairs. The graph-only head still has a fitted intercept; its output is not an abstention when no graph is selected.
- FEC admits combined guided features if validation NLL improves by at least 0.02 and accuracy does not decrease. No test outcomes enter acquisition, fitting or selection. At eight physical validation episodes this is a weak test.

## Main results

Controlled independent test, n=300: guided graph-only 300/300; receipt frequency 268/300; tick frequency 154/300; random 151/300; shuffled outcomes 240/300; recency 148/300. Guided+recency 278/300. A strong receipt-frequency control and the shuffled control still do well because the necessary relation is frequently present at receipt times and sometimes survives heuristic selection. The result is not proof that external outcome association is necessary for every problem.

Null labels: heuristic selected 27 relations over five seeds, FEC admitted 3/5 graphs; guided graph-only 148/300, FEC 149/300 vs recency 156/300. This exposes multiple-comparison false discoveries and inadequate small validation.

Physical test, four organisms (two new plus two archival), n=96 per condition:

| representation | immediate | after sleep |
|---|---:|---:|
| recency | 94 | 84 |
| guided | 62 | 50 |
| receipt frequency | 42 | 51 |
| tick frequency | 56 | 54 |
| random | 51 | 44 |
| shuffled | 48 | 53 |
| guided+recency | 94 | 84 |
| FEC | 94 | 84 |

New organisms only: recency 48/48 immediate and 45/48 after sleep; guided 32/48 and 26/48; combined identical accuracy to recency. No physical FEC admission (0/4). One new seed had inadequate class support (per-partition minimum) so no guided pairs; empty-graph prediction uses fitted bias only.

## Additional exploratory multiple-search correction

After observing the null result, `permutation_genesis_34.py` was added. This is a **post-hoc diagnostic on the same recordings**, not a new independent validation. On the growth data only, reconstruct candidate states, use 199 within-partition label permutations preserving class counts, compute maximum score over eligible pairs for each permutation. Retain up to six candidates with Monte Carlo adjusted p=(1+#null maxima >= observed score)/200 <=0.05, score>=0.15. Under an exchangeable global null this is a max-statistic calibration; dependence of sequential physical features and outcomes may violate exchangeability, so the physical p-values are exploratory, not causal evidence. Inadequate class support skips the test. The additional test requires retaining the full growth receipt matrix; its cost is not included in native ATP. Five controlled positive runs retain exactly one necessary pair each, 300/300 graph-only, combined 283/300; null runs retain zero pairs and admit zero graphs. Physical graphs shrink 18→1 across four organisms. The surviving (36,169) pair on 9901 has adjusted p=0.03; not admitted by FEC. Strict graph-only accuracy is 50/96 immediate, 44/96 after sleep; FEC leaves recency unchanged. This demonstrates that more rigorous selection can reject false correlations but may remove predictive yet insufficiently confirmed candidates; it does not demonstrate a universal significance procedure.

## CRR audit

The primary bank scans all candidate pairs at commit only, 366,720 candidate visits for 20 receipts at 192 sources; dense acquisition arrays total 733,456 bytes (not counting object overhead, pending, last/release arrays or temporaries). Strict physical selection stores 366,720 bytes of int8 receipt state per analyzed seed with sufficient class support; it performs an estimated 207,264,000 scalar products across three physical seeds, excluding other operations. These are algorithmic counts, not measured energy, runtime savings or full memory consumption. The diagnostic compare paths are research overhead, not production paths. Primary 583,680 and strict 116,736 frame-by-graph equality checks against independent timestamp-based reconstruction, 700,416 total (not unique physical frames). Both saved analyses exactly repeated. Native topology and decoder unchanged.

## Reproduction

Run in the existing I-33 environment (PyTorch, NumPy; reduced CPU harness):

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_genesis_34.py  # writes only the two new seeds
python analyze_genesis_34.py --verify
python permutation_genesis_34.py --verify
python summarize_34.py
python -m unittest discover -s tests -v
```

Archived physical frames, per-seed outcomes, selection audits and summary are in results/. All 225 tests passed. The two new tests validate strict positive/null control and independence from future labels/events. No test-only feedback used for fitting. The permutation variant was designed after observing primary failure; repeatability is not independent replication.

## Next: I-35 — Action-Conditioned Structural Genesis

Move from class association to a small action-dependent world with an actual consequence after committed action. Compare intervention/reward-conditioned relation growth against supervised association, receipt-frequency and simple tabular baselines, independent distractors and new causal regimes. Include negative controls with shuffled feedback and changed action mappings; count external interactions, candidate visits, retained pairs and virtual comparisons separately. Use held-out feedback for confirmation and reserve a fixed small exploratory budget. Do not equate correlations with causes, or infer universal knowledge from one toy world. Revisit physical host integration only once functional advantage is shown.
