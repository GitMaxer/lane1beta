# A22 · Adaptive width calibration and unknown-pair failure mode

Actual EWT dev calibration (pinned hash in script), held EWT/GUM/PUD
triples disjoint from CAL whole triple. Three fresh BPE encoder seeds
8701..8703, same canonical input. Query known subject+verb from bank or
actual pair explicitly absent from bank. Gaussian/noise not injected in
this phase. Candidate top score and margin thresholds selected from
fixed grid using CAL ≥8 known issues,≥95% precision,0 unknown issues.
No HELD tuning. Sequential 64→256→512, compare fixed512 using same CAL
and always512. All 50,257 candidate scores.

| bank | held known / unknown | adaptive correct / wrong known / false unknown | fixed512 correct / wrong known / false unknown |
|---:|---:|---:|---:|
|2|431/431|431/0/3|431/0/0|
|4|431/431|429/2/4|431/0/0|
|8|426/426|417/1/5|416/0/0|
|16|417/417|260/0/1|260/0/1|

Adaptive gate has false unknown even after zero CAL unknown acceptance.
It does not establish source authority. Independent prefix scoring
logical coordinate cost per query (known+unknown) 448.9,565.3,651.0,832.0
vs fixed512=512. At load2 lower cost but extra false accepts; beyond
2 not even a cost benefit with independent reads. Do not select as
default. Prefix reuse could reduce arithmetic, but correctness first.
At 16 always512 yields 377/417 correct known, gate sacrifices coverage.
Source-current conjunctive evidence should independently refuse missing
or ambiguous pairs; no source-target mask or retries used here.
1/1 test CAL unknown refusal; all data detached.
