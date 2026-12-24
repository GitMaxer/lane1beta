# Ziwago SCCO I-28 — Functional Availability Control

Additive research branch over I-27. No production host files changed. The new controller estimates reliability of a frozen diagnostic readout; it does not select classes, generate new logits, repair tissue, infer causes, or actually withhold host outputs. No physiological energy budget or autonomous recovery was implemented.

## Mechanism
`ziwago/scco/functional_availability.py`: five pre-outcome scalar observations: maximum old-head probability, mean end-of-episode release ATP/(1+(ADO/.35)^2), mean binary spike density over the presented episode, novelty (1 minus maximum Jaccard similarity to 32 initial age vectors, joint silence treated as zero similarity), fresh-age occupancy at end. Uses 3 age bands [0,12), [12,36), [36,96) from 192 zones/ports, external tick only. Episode boundaries supplied by driver. Independent ridge logistic reliability regression on earlier completed correctness, standardized features (scale floor .02), clipped standardized values +/-5, ridge 4, intercept penalty .1. Inference sees no true class, does not alter head. The 16 float64 model values occupy 128 bytes, excluding reference features (32*3*192 uint8=18432 bytes), RecencyBank, temporary arrays, feature extraction and host state. The API does not enforce a fixed reference count; experiment uses 32. Phase gate rejects any episode containing non-awake ticks. Calibration threshold is fixed by the descending score at ceil(.75*n) on awake calibration data, not tuned with labels; ties may admit more. Actual test coverage need not match calibration. Retrospective matched-count comparison chooses the top 75% of test scores without labels; this is a ranking diagnostic, not deployable online. No causal inference from feature coefficients.

## Physical protocol
Historical I-27 seeds 6607/6701/6803: 72 held episodes (all awake) for reliability fit. Different historical seeds 7207/7307: 48 held episodes, 35 awake, for threshold calibration only. No test seed enters either. New seeds 7403/7507: same I-27 continuous physical protocol, no runtime resets, reduced CPU 3x64, native calcium mode, no physical learning/replay, old diagnostic readout fitted only on its own first 32 reference examples. 12 repeat anchors before natural sleep and 12 after, 24 new held examples on each organism (new gaps 24/36 ms). Both wake at 3000 ms, all 48 held episodes completely awake. 14580 new physical ticks. 38616 historical ticks; 53196 total recency frames independently checked against last-event oracle. Separate completed past outcomes train reliability; new test targets used only for evaluation. This is offline chronological scoring, not a live integrated gate. Phase counts and event boundaries from recorded physical traces.

## Results
Base 34/48 correct (70.83%). Frozen combined gate accepts 43/48 (89.58% coverage), 32 correct/11 errors (74.42% accuracy among accepted), rejects 2 correct and 3 wrong. Chemistry-only accepts 46/48, 34 correct/12 errors (73.91%), rejects 0 correct and 2 wrong. Confidence-only accepts 28/48, 21 correct/7 errors (75%), rejects 13 correct and 7 wrong. Calibration accepted 27/35 awake for each method; 13 non-awake were excluded. Matched count (36 of 48): confidence 27, chemistry 30, telemetry without confidence 29, combined 29 correct. Pooled awake ROC-AUC: confidence .61134, chemistry .81933, telemetry .79412, combined .80462. Within-seed AUC chemistry .81481/.81250, combined .87037/.75000: mixed results. No demonstrated advantage of the combined model over chemistry alone; score not a calibrated probability guarantee, no statistical significance asserted. Rejecting changes coverage and does not create correct answers. Small independent test n=48 on 2 seeds; chemistry association not causal.

## Controlled evidence test
Synthetic (not physical) telemetry and outcomes, seeds 7603/7703/7807, 180 fit/120 calibration/120 test. Three regimes sampled independently: ordinary, suppressed activity, high novelty. Correctness probability .97 in ordinary vs .13 other regimes; confidence and release intentionally uninformative. Base 51/120. ROC-AUC combined .83234, telemetry .83376, confidence .49616, chemistry .47798. At fixed historical threshold combined 46/104 correct, confidence 40/96, chemistry 41/97; matched 90 responses combined 45/90 vs 38/90 confidence/chemistry. The 75% coverage target exceeds prevalence of correct examples, limiting precision; no tuning on held data. This only tests known designed correlations.

## Reproduction
```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_availability_28.py
python analyze_availability_28.py
python analyze_availability_28.py --verify
python -m unittest discover -s tests -v
```
191 tests (5 new). Repeat analysis is exact; physical acquisition itself not rerun. No user corpus is used or redistributed. Detailed scores, per-episode predictions and gate decisions in `results/availability_28.json`.

## Next
Keep chemistry as a strong baseline. Study causal interventions with equal-time paired branches and prospective recovery actions (continue/re-present/rest/abstain), using new independent tasks and seeds. Compare total reward/cost and correct answers per opportunity, not selective accuracy alone. Distinguish reliable abstention from actual recovery of function; avoid declaring causal diagnoses from telemetry. No operational integration or language advantage demonstrated.
