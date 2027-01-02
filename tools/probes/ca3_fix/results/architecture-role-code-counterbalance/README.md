# Stage120 — native role/code counterbalance and source cue decomposition

Pinned parent ae24f7277; prereg+instrumentation 4184cf9. Same physical owner initial digest/W/bank/clock, native initial decisions and raw receipts 16/16 both mappings. Original complete replay historical Stage116 raw32/32, all 3 train waves schedule, credits/W/bank/clock, first and teacher STOP feature16/16 exact. Reversed uses identical input prompts and lessons, swaps only two response codes (not source). Both 363 training ticks, real updates66/69; 64 free, 874 eval ticks, 726 train ticks, 135 updates; guards exit0 peak864.7/758.1 MiB. All 64 actual observed cue captures (32 first,32 teacher STOP) validated transmitted hash equals native presented input. Exact owner restores on every case.

| Mapping | train exact | heldout exact | heldout pairs | heldout first winners | genuine teacher STOP heldout |
|---|---:|---:|---:|---|---:|
| original |4/4|6/12|0/6|4171 blue ×12|12/12|
| reversed |2/4|6/12|0/6|4171 blue ×12|12/12|

Training actual exact in reversed drops from4 to2 (all blue). Heldout 2266 red exact0/6 in both, blue6/6 in both. All heldout first eventful, immediate EOS0, identical winning ID across both mappings12/12 even though correct code changes for every prompt. Matched heldout paraphrase both exact2/4 in both, **not** role sensitivity. Constant-output baseline—not successful knowledge transfer, despite aggregate6/12. STOP remains available and correct on heldouts under genuine teacher prefix: primary failure is content discrimination, not absence of events or EOS. Role code assignment changes native train trajectory and W/bank, but same fixed source still collapses to same arbitrary token. This supports code-specific bias on this fixture, not a universal hardware or lexical bias claim.

## Actual pre-Mesh cue geometry (train-only nearest-class descriptive audit)
| Component | original heldout same-target nearest > opposite /12 | reversed |
|---|---:|---:|
| raw q / syntax query |10|10|
| learned readout cue |9|8|
| episodic cue |10|5|
| TDR cue |3|3|
| normalized Mesh state |8|6|
| transmitted native input |8|6|
| actual decoder feature |7|6|

Q and syntax query identical16/16 across mappings. Learned readout cue changes16/16 (median cosine .89087), normalized Mesh-state changes16/16 (.99140), actual decoder feature changes16/16 (.97272). No valid heldout nonzero apical cue (4 valid train). TDR ties dominate its rank audit; zero norms excluded, no extrapolated heldout fits. Source nearest geometry is not causal proof: 10/12 source nearest is descriptive evidence that some role signal is available before mixed cues and physical Mesh read. It weakens in downstream representations; full-vocab native W still selects one code. Target-vs-alternate contrast median +.05373/+ .02607 despite half wrong (class-stratified report in summary); target-vs-EOS +.45412/+ .85495, no immediate EOS. Neither margin median nor aggregate accuracy qualifies paired performance.

Interpretation: jointly examine learned-source cue mixing, source specificity and actual decoder credit before trying another STOP shift. No source modification, no label-conditioned mask, no heldout fitting, no default promotion. Independent fixed 2393 counterpart preregistered separately. Reproduce with `probe.py --assets ASSET_ROOT --seed 2391 --arm neutral --mapping original|reversed` (separate arms, disk TMPDIR, one thread, same CPU versions); run audit.py with uncompressed files and guard logs. See SHA256SUMS and summary.json.
