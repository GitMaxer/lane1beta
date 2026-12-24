# Ziwago SCCO I-27 — Chemical Contextual Adaptation

Additive research branch over I-26. No previous file or production host module is modified. This release adds a bounded diagnostic feature adaptation mechanism, **not** physical receptor plasticity, not an operational second decoder, and not autonomous calibration.

## Mechanism
`ziwago/scco/contextual_adaptation.py` contains a bounded `ReferenceBank` and `LocalContextMap`. Reference responses are taken from the same organism's previously observed trajectory, not a counterfactual branch. Cue IDs are assigned by the experiment driver, which repeats exactly the generated input tensors; the bank does not authenticate sensory identity or generate cues. The analysis builds normalized reference features from recorded original responses using old-head training statistics. It is not a live replay queue or a joint checkpoint.

For each normalized age feature x, with zone ATP a and ADO d, fit a regularized residual with basis `[1, x, a-.5, d-.5, x*(a-.5), x*(d-.5)]`. The fixed local control uses only `[1,x]`. Solve independent ridge systems with lambda=2 and clip correction to +/-2, output to [-8,8]. No cross-source or cross-band mixing. The context map only applies within the per-zone rectangular range of calibration ATP/ADO observations, expanded by 0.1 in each coordinate; this guard is not a proof of interpolation within the joint data distribution. Out-of-range features remain identical to baseline. ATP/ADO measured at the episode end, calcium not supplied; no label, context classification, or readout weights enter `fit_context`. The same old diagnostic linear head remains frozen. FEC-style admission on validation anchor re-presentations requires mean NLL gain >=.02 and >=3 positive individual gains, choosing best qualifying map or identity. The threshold is engineering, not statistical significance. Reference/validation cue IDs are part of the old head's training cues, not novel cues; held-out examples are separate. Shuffled-context control preserves cue pairing but permutes calibration chemistry. Newly fitted diagnostic head sees only the same 16 calibration rows and labels, never used operationally. Maps are fitted and applied offline in chronological order, not actual host callbacks. No energy accounting.

## Protocols and results
- Controlled seeds 6907/7001/7103: 24 remembered anchors, two chemical levels .15/.85, 40 held-out per seed at .25/.75, synthetic additive context offset and fixed known binary decision rule. Fixed 62/120, static 66/120, contextual 112/120, context shuffled 66/120, I-26 paired 120/120. Artificial corruption, not biological simulation.
- Physical seeds 6607/6701/6803: reduced CPU Ziwago 3x64, I-13 calcium mode, native physiology, same three active routes locked during presentation, no plasticity/replay or decoder learning in physical host. 32 initial fit examples (first 12 stored as reference), 12 repeat before requested sleep, then after first natural wake repeat 12 again, followed by 24 unseen order examples (gaps 24/36 ms versus 0/12 in initial fit). Fit 8 distinct cue IDs repeated twice (16 rows), validation 4 other IDs repeated twice (8 rows). Context and head never fit on held-out examples. All 72 held-out episodes entirely awake, 22596 host ticks, 3/3 wakes after 3000 ms. All192 fixed 55/72 (NLL .61775), static 56/72 (.49180), context 54/72 (.66934), shuffled 54/72 (.66874), paired 58/72 (.59788), FEC 56/72 (.59509). Functional52 fixed 52/72, context 52/72, paired 58/72, FEC 56/72. Variance52 fixed 55/72, FEC 59/72. Context support fraction all192 .39815. No established benefit of chemistry-dependent map. FEC selected paired on only one seed for each representation, rejected all local maps in this first experiment.
- Additional rolling seeds 7207/7307: same initial 32 and 12 repeats before sleep; 2 successive blocks of 12 replay anchors + 12 held-out examples after wake. Frozen map calibrated on late + recovered0; rolling map for second block uses recovered0 + recovered1 instead, equal 16 fit/8 validation rows. Both applied to identical recorded streams, no test examples fit either map. 16020 additional host ticks, 2/2 wakes at 3000 ms. First held block entirely awake, all192 fixed 21/24, context 16/24, FEC 20/24. Second block context support .11111 frozen -> .77778 rolling, both context maps 9/24, fixed 9/24. FEC frozen 12/24, rolling 10/24 (NLL 1.03183 -> 1.99826). Only 11/24 second-block episodes wholly awake, all192 fixed/context frozen/context rolling each 4/11. Natural second sleep confounds combined scores; no pure awake equal-duration control or causal sleep-specific claim. All anchor episodes awake. 107/120 total independent physical held episodes fully awake across distinct protocols; do not pool accuracy across these protocols.
- Resource payload: for 192 sources/576 features local context map 32352 bytes vs paired 161280 bytes, ~79.94% smaller; 52 sources/156 features 8832 vs 43680 bytes. Reference payload 55296/14976 bytes respectively (12 float64 vectors). Excludes cue storage, Python objects, transient dense design arrays, cost of repeated physical cues, old head, ATP and runtime. No speed gain demonstrated.
- All 38616 recorded recency frames independently verified with a vectorized last-event oracle, repeat analysis JSON exact. No physical capture rerun. 186 tests, including four new tests.

## Reproduction
From branch root (same CPU dependencies as I-26):
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_context_27.py
python capture_rolling_27.py
python controlled_context_27.py
python analyze_context_27.py
python analyze_rolling_27.py
python analyze_context_27.py --verify
python analyze_rolling_27.py --verify
python summarize_27.py
python -m unittest discover -s tests -v
```
Recorded trajectories, detailed scores, phase counts and calibration support ranges in `results/*27*`. No user corpus is redistributed or used in these experiments.

## Next
Prioritize detecting whether a representation remains functionally informative during sustained awake operation, before fitting further maps. Test phase-qualified anchor scheduling, novelty/coverage detection, matched calibration cost, and whether state-conditioned source selection or physical local receptor plasticity provides held-out benefit. Need awake duration controls that preserve the native physiology, independent cues for validation and a genuine temporal/language task. Do not equate wider chemical coverage with improved function or force adoption of context-dependent maps.
