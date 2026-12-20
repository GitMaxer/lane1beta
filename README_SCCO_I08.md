# Ziwago SCCO I-08 — Functional Engram Credit (FEC)

Experimental add-on to I-07, not a production language decoder. No existing source file or host behavior is changed. All FEC operations are offline, on a separate adaptive mesh and its committed observation records. No full SCCO runtime integration or actual host REC action hook is claimed.

## Mechanism and constraints

`ziwago/scco/functional_credit.py` implements:

- `PredictionLedger`: bounded receipt buffer, one outstanding prediction, monotonic action IDs and observation times, binary prefix copied at commit, target provided only at a later resolve. Reject invalid/duplicate receipts. The experiment reconstructs these boundaries from already recorded streams; it is not an online host-action ledger.
- `choose`: forward group selection by the decrease in held-out validation negative log-likelihood, `gain = L(current) - L(current + candidate)`. Train a new linear head (same family, regularization and fixed iteration count) for each comparison. Scaling uses fit data only; minimum gain 0.015 nats. Stop when no candidate meets threshold or budget exhausted. Test receipts are not passed to selection. Candidate discovery is unsupervised on the earlier fit observations; training labels are subsequently available. These are replay/refit marginal utility estimates, not causal synaptic gradients or same-head counterfactual reward.
- `cold_consolidate`: construct an entirely new frozen first-level SEM mesh, preserving source association and local chemical zone when compacting slot IDs. Source scout remains intact. No hierarchy/recurrent edges supported by this restricted procedure; no slot reuse in a live decoder. New decoder is fitted only after consolidation. Existing `save_memory`/`load_memory` cold checkpoint format remains unchanged. Exported corpus configuration JSON contains exact graph-independent constructor fields; the accompanying memory JSON includes compatible fingerprint. There is no automatic attachment of these configurations to a host.

No new information is routed around the binary tissue. The diagnostic head uses binary prefixes only, flattened (one frame on motif task, 24 frames on corpus task), standardized by training observations, with an intercept. Head fitting uses Adam for 100 steps; L2 .1 (motifs) or 10 (corpus, strong regularization motivated by I-07). The actual graph is installed and replayed separately in every comparison; exact equality of base spikes and of each retained SEM spike at its explicitly remapped address is asserted. All candidates and control graphs are frozen before processing held-out test sequences. Physical replay starts from a cold state; no restored live physiological state or online action selection. Training data is replayed with the final candidate graph after discovery; thus this is a retrospective offline evaluation, not prequential accuracy. Removing contacts preserves other spikes only under the independent-level restriction. The functional procedure may miss synergistic groups and overfit validation; it has extra decoder fitting costs. Physical output width is unchanged, so contact count is not total RAM or latency.

## Controlled future event task

A or B is presented simultaneously with two independent, always present distractor sources D and E; a common C follows after two ticks. The future target U or V occurs only after seven idle ticks. 8 base ports; temporary 8 first-level and 1 unused second-level slot; predictive growth, power .25; fixed ATP .8/ADO .25. First 80 episodes are discovery/fit, next 80 are selection validation; 100 test episodes with delays 1/2/3 (training delay 2). Five new permutations (211,313,419,523,631) after pilot 13. One active SEM slot in functional/frequency controls; all-candidate control retains four learned contacts. At the decision all base inputs have the same final C frame. A single informative A-C or B-C engram suffices; absence predicts the other class. No handwired candidate associations. Frequency selects by the number of prefix events; two distractor pairs fire 160 times each in 160 training/validation episodes, useful pairs 80 times each. No-target-information control independently randomizes the actual target; shuffled-credit control permutes targets in fit/validation only, then fits final head with actual labels. All-candidate and frequency also get actual labels when fitting their final heads.

| Method | Balanced accuracy, 500 held-out predictions | Active SEM contacts per run | NLL (nats) |
|---|---:|---:|---:|
| Functional | 100% | 1 | .1770 |
| Frequency | 50% | 1 | .6931 |
| Fixed current frame | 50% | 0 | .6931 |
| Shuffled credit | 50% | 0 | .6931 |
| All candidates | 100% | 4 | .1132 |
| Fixed full prefix pooled | 100% | 0 | see history_control_08.json |

Five noise runs: functional admits zero of 20 trial contacts; frequency admits five; chance balanced accuracy 50% for both. In noise/shuffled-credit control one spurious structure is selected, so no universal false-positive guarantee. On true motifs all 5/5 selected pairs are useful, with 4->1 contacts and 1500->250 emitted SEM events over test episodes. The full-prefix BSSC control solves the task too. These results establish selection under a one-frame decision constraint, not general predictive superiority. NLL is worse than all candidates despite equal accuracy. 23,416 motif ticks and 23,420 noise ticks per original trajectory summed across seeds; virtual replays add work. Separate history control repeats 23,416 ticks. Pilot excluded from these aggregates.

## Fresh corpus experiment

Use supplied BPE assets (hash-verified) and TinyStories + UD English EWT. `prepare_corpus_08.py` selects 120 train/60 test text windows from 180 exact-document-distinct records, excludes I-05/I-07 exact-document hashes and triples. Balanced by source and six target IDs; document hash partition. Exact deduplication only, no semantic dedup. Same 180 windows presented in random order within each phase to two new CPU hosts (1237,1423), 3x64, I-06 calibrated physiology, host learning disabled; 12 ticks/token, 6480 continuous physical ticks per seed. The first 80 ordered train windows are discovery/fit, remaining 40 are selection validation; 60 test windows never enter selection. No host reset between windows. Prediction uses only first two tokens, not the third. Six possible targets (the/of/and/to/in/that), not full-vocabulary prediction. Both hosts see the same documents; 120 predictions are not 120 independent test documents.

BSSC gain 3.0, 52 base ports, 11 temporary first-level slots + 1 unused second-level slot, candidate limit 512, power .25, predictive growth. Final budget 4. All 22 trial contacts fail the .015 nats validation criterion; best gains .0001973 and .0005882. No functional graph is consolidated in either host. This is a conservative rejection of evidence, not proof that all candidate structures are inherently useless.

| Method | Mean held-out accuracy | NLL |
|---|---:|---:|
| Fixed BSSC | 16.67% | 1.78205 |
| Frequency, 4 contacts | 18.33% | 1.78182 |
| FEC (zero admitted) | 16.67% | 1.78205 |
| All candidates | 16.67% | 1.78244 |
| Backed-off lexical counts | 26.67% | 1.73273 |

Uniform chance 16.67%, uniform NLL log(6)=1.79176. No meaningful language improvement. Independent cold replays show retained contact outputs equal to all-candidate outputs for all frames. All-candidate SEM test events zero in both hosts. Later physiology differs markedly: mean release .6555 -> .3485 -> .2427 across fit/validation/test, SEM events 480 ->16 ->0, base active frames 2599/5760 ->813/2880 ->575/4320. This association is not a causal isolation of chemistry: input patterns, trace availability and physiological state also change. Selection cannot distinguish unavailable from unhelpful in this release. Frequency improves accuracy by two predictions despite zero SEM test events, due to changes in fitted head parameters, not evidence of SEM inference-time contribution.

## Reproduction

Run in the existing reduced CPU environment. The previous PyArrow placeholder applies only to tests, not production.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest discover -s tests -v
python prepare_corpus_08.py /path/to/ziwago_parallel_research_corpus_only.zip --assets /path/to/tokenizer
python capture_08.py --assets /path/to/tokenizer --workers 2
python run_credit_08.py --pattern nothing --workers 2 --output motif_08.json
python run_credit_08.py --corpus-only --workers 2 --output corpus_credit_08.json
python run_history_control_08.py
python diagnose_credit_08.py
python summarize_08.py
```

Already recorded NPZ streams allow running the last five commands without the host/corpus. Pilot result in `pilot_08.json`; `--pilot --pattern nothing` reproduces it. All 74 tests passed, including eight new ledger/credit/cold-projection tests. No existing I-07 files changed. The new corpus recording and offline FEC are distinct operations: no new FEC runtime path was attached to `Flat.step`. No GPU/large trained checkpoints or real dialogue tested.

## Next: I-09 availability-aware credit

Before interpreting failure to improve as lack of utility, track exposure and physiological availability of each candidate, then compare matched conditions on held-out training-only episodes. Separate `untested/unavailable`, `tested but unhelpful` and `supported useful` states. Investigate prolonged metabolic load, recovery/wake/sleep schedules and bounded SEM receptor calibration on fresh validation streams. Measure interference and resource cost, not just activity. Then test larger predictive context samples, stronger lexical baselines, and only afterward add live REC/VSG/CRR integration with versioned stable slots and transactional graph changes.
