# CAM Phase CXXXVI — explicit floating-point fusion portability

**Status:** narrow repair of detached experimental fusion and its
historical audit. No native default change or admission.

The exact CXXXIII [CI Tests run 52457063116](https://github.com/GitMaxer/lane1beta/actions/runs/52457063116),
job 162276726126, failed the historical modal archive DEV calibration
assertion under Python 3.11.18 (796 CAM tests passed, one failed;
curated CPU 2887 passed, eight skipped, fifteen subtests). Local
Python 3.12.16 passed that same fixture. The Python built-in float
sum changed accuracy with Python 3.12; see [sum documentation](https://docs.python.org/3.12/library/functions.html#sum).
[math.fsum](https://docs.python.org/3.11/library/math.html#math.fsum)
provides an explicit accurate sum available across supported versions.

## Exact localization

The archived weighted four-modal scoring used interpreter-dependent
sum. For all modalities equal 1 and weights (.7,.1,.1,.1),
sequential pre-3.12 summation is 0.9999999999999999; the compensated
sum is 1.0, crossing a threshold exactly at 1.0. No native model
learning, physical ticks, or archive corruption was implicated.

The corrective implementation uses explicit math.fsum for reliability
weight validation and score accumulation. The independent archival
audit does likewise after separately independently reconstructing the
native modal witness arrays. No threshold relaxation, no changed
rank tie-break, no edits to historical raw evidence or selected choices.

An actual archive-based comparison emulates pre-3.12 sequential
addition and checks the new runtime and historical independent audit:

| Check | Result |
|---|---:|
| Full original DEV grid |693/693 exact with explicit sum|
| Legacy DEV grid mismatch |14/693|
| Legacy DEV rank-panel differences (some FP64 scores differ, not necessarily winner) |5739|
| Actual historical HELD rank panels, selected raw/fusion |5760/5760 exact|
| Legacy difference for the selected HELD rank panels |0|
| Independent exact rational sum of rounded binary64 products |4096/4096 exact|

The exact same raw archive uncompressed SHA256 remains
7c7ad016fd3dfb2a8f89522a8c6fc5e155c0faebe748df30c4fbf9ea0db86b7a.
One reproduced example: weights (.7,.1,.1,.1), threshold1.0,
margin0 has archived263 correct DEV choices; naive legacy0.
No claimed historical CXXXIII CI success on its original SHA.
Corrected CI must be checked on the new exact commit. No blanket
permission for other experimental mechanisms.

Reproduction: with the repository's CPU requirements installed, run
`python tools/probes/cam_sensory_fusion_portability_audit.py docs/archive/cam_phase133_sensory_modal_fusion_2026-12-29.json.gz --out /tmp/portable-fusion.json`.
Boundary-focused regression verifies exact threshold1.0 with no
tolerance relaxation and checks a deliberately naive legacy negative.

## Additional cross-host audit localization

The exact CXXXIV [Tests run 52458619508](https://github.com/GitMaxer/lane1beta/actions/runs/52458619508),
job 162281823084, confirms the inherited fusion audit failure and a
second independent error-magnitude assertion: NumPy's independently
computed max cosine residual was 6.66e−16 instead of the archived
5.55e−16. 799 CAM tests passed, two failed. This scalar residual is
a measured diagnostic (not a decision or source witness); exact
equality across different BLAS/CPU reduction implementations is
not an appropriate assertion. Keep all raw hashes, exact output
decisions, calibration/rank counters and witness checks unchanged.
Both CXXXIV and CXXXV archive tests now independently require
diagnostic residuals strictly below 1e−10 in measured and saved
reports, much tighter than their per-row audit cutoff 2e−6.
Do not rewrite historical measured residual values.

## Local verification

3692 curated CPU tests passed (8 skipped, 15 subtests), 1006
NightLab tests passed on the repaired computation. After the test-only
portable diagnostic-bound correction, reran the final focused suite:
14 passed (including historical archive audits). Runtime source was
unchanged between these passes. CXXXV native acquisition and archive
remain tied to its preceding exact commit. Both commits are published
together so the next CI validates the repaired tip.
