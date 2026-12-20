# Ziwago SCCO I-32 — Qualified Episodic Reconstruction / E[ ]

Additive research release over I-31. The author-provided E[ ] conceptual study is mapped to SCCO in `E_FRAMEWORK_I32.md`. The E/G series figures in that document are author-reported, not independently reproduced. I-32 operationalizes separation of external observation and internally derived hypothesis, functional qualification, geometry and explicit storage cost. No production host files are changed.

## Mechanism and limits

`ziwago/scco/qualified_reconstruction.py` provides immutable `ObservedEpisode` (namespace, generation, episode, origin clock, segment addresses, packed event payload, int64 prior indices), `ExternalRepeat` (later physical observation tied to same identity and slot), `QualifiedHypothesis` (virtual age representation and admitted-event mask, with trace and repeat digests), `ExternalCalibration`, `ReliabilityMap`. ExternalCalibration accepts only observed pair types, disallows duplicates and nonchronological evidence per slot, caps pair count, and never accepts QualifiedHypothesis. Frozen maps do not mutate during reconstruction. Namespace/generation are supplied by the trusted driver, not automatically authenticated against host topology. Direct Python object fabrication is not prevented; this is an API boundary, not a security sandbox. Per-slot watermarks permit the matched branch protocol. Physical repeats are not historical truth. No live clock, chemistry, SEM, learned head or plasticity update occurs inside the module.

For source i and fragment slot s, N is the number of repeated events and H the number exactly matching a previously recorded event at the same relative frame. Q=(H+1)/(N+2), with beta(1,1) smoothing. Admit novel repeat events only for sources with N>=4 and Q>=.25. These thresholds were fixed before physical analysis, not optimized from held examples. The statistic is reproducibility of observed events, NOT truth of unobserved past. Real repeats can differ because of timing jitter and changed cortical state. The map uses two uint32 count arrays, 2 slots × 192 sources × 2 × 4 bytes = 3072 bytes. The event store chooses the smaller of sparse uint32 flat indices and bitpacked binary arrays. Prior memory stays dense. Decoding uses temporary dense arrays; no speedup claimed. Qualification never removes original recorded events.

## Controlled result

3 seeds, each 12 calibration pairs and 40 held masked examples. Correlated spurious events on unreliable sources plus occasional contamination on reliable ones. Union: 106 true additions, 261 false, precision .288828, recall .883333; qualification: 106 true, 21 false, precision .834646, recall .883333. Exact reconstructed trace 0 vs 88/120. Both 106/120 correct order. No task accuracy advantage. Internal reconstruction leaves frozen evidence unchanged; tests reject feeding hypotheses back into calibration.

## Physical protocol

4 new seeds 9301, 9403, 9503, 9601; reduced CPU host 3×64, native learning and replay disabled, route lock, calcium mode, I-29 Trial setup with a frozen diagnostic readout. Each seed has 8 calibration primary episodes, two 12-tick repeats committed chronologically per episode; 4 separate validation and 8 held episodes with two matched 12-tick repeat branches, each rolled back. Calibration repeats are real committed physics; second calibration repeat follows first, whereas validation/test repeats start from identical primary state. This is a protocol difference. No target labels needed for agreement counts; only validation labels used to choose one slot/no action via fixed FEC criterion (>=.01 NLL gain, zero spoiled validation answers, >=3 awake validation examples). No held outcomes used by choice. No autonomous cue addressing: environment supplies two slots. All 80 primary episodes and 160 repeats fully awake; all four initial sleeps 3000 ticks. 64 committed calibration pairs; 96 virtual hypotheses independently checked against sequential oracle and runtime/bank unchanged. 30,468 executed physical ticks, 29,316 committed, 1,152 alternative ticks. 144 exact restores and 464 endpoint oracles. All 176 archived primary/qualified probabilities replay exactly from stored numeric decoder and raw primary/repeat events. Raw events/priors/repeat starts saved in NPZ, not all host states or chemistry. Analysis repeats exactly.

Held functional results (32 tasks):

| Method | Correct | Repairs | Spoiled | NLL |
|---|---:|---:|---:|---:|
| Base | 15 | 0 | 0 | .985494 |
| Physical first | 13 | 0 | 2 | 1.158711 |
| Physical second | 14 | 0 | 1 | 1.086322 |
| Union first | 17 | 2 | 0 | .953347 |
| Union second | 16 | 1 | 0 | .937704 |
| Qualified first | 16 | 1 | 0 | .983288 |
| Qualified second | 15 | 0 | 0 | .968528 |
| FEC (all four seeds select no action) | 15 | 0 | 0 | .985494 |

On unmasked records 7167 repeat events absent from original observation were proposed, 200 admitted. For historical fidelity diagnostic, randomly hide half of original events in each addressed test slot before applying same frozen map; no recalibration. 4364 hidden events. Union recovers 1068 and adds 7167 absent-in-full-record events (precision 12.969%, recall 24.473%); qualification recovers 116 and adds 200 absent-in-full-record events (precision 36.709%, recall 2.658%). False additions reduced 97.21% but true additions reduced 89.14%. These are comparisons to a recorded history with artificial masking, not a claim about actual unobserved physical events. Functional test on unmasked data is separate. All qualification variants have identical NLL to base on validation, hence none approved. Baseline is weak on these new seeds and no language evaluation was performed. No autonomous functional benefit demonstrated.

## E[ ] geometric diagnostic and resource accounting

D uses Jaccard distances between final age representations on the same held stimuli within seed. Mean over four seeds Ψ=||D_reconstructed-D_base||_F/(||D_base||_F+1e-12): union first .127603, qualified first .003774, union second .018674, qualified second .001084. Smaller deformation does not imply better function; qualified first has worse NLL than union first, and FEC approves neither. This is deformation of diagnostic representations, not geometry of physical connectivity or mutual information. No cross-seed convergence claim.

Across 80 sealed original traces 41 use sparse indices and 39 packed bits. Event plus prior payload 214,100 vs 1,233,408 bytes for dense I-31 arrays (82.64% reduction). Excludes metadata, repeats, calibration map, decoded temporaries and allocator overhead. No measured ATP/joule or whole-host speed improvement. A complete CRR accounting would include the extra physical observations (12 ticks per repeat), virtual reconstruction and verification cost, not just storage.

## Reproduction

```
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python capture_qualified_32.py
python analyze_qualified_32.py
python analyze_qualified_32.py --verify
python -m unittest discover -s tests -v
```

213 tests passed (6 new). The archive contains new raw NPZ and decoder parameters, results and test log. User corpus not used or redistributed. E[ ] source text not redistributed; the engineering mapping is included. I-32 is an experimental sidecar, not integrated operational SEM or native language output. Next: test functional structural supports with constrained ablations, compare temporal tolerance and functional equivalence to strict frame fidelity on fresh calibration/validation/test data. Avoid self-confirmation; use external verification for acquisition, internal simulation for search. Measure geometry and resource cost separately from functional accuracy.
