# P116 — first-loss localization of the native direct-source positive control

P112 failed even with direct external source stimulus (15/48 Mesh). Before
training M readout again, determine whether cross-lexical distinction exists
in the actual source input, and whether physical responses preserve it
after neutral query changes. This is diagnostic only.

Fresh frozen Flat seeds 10301/10309. Three fixed angular gains .25/.5/.75;
same-owner/RNG restore every arm, eight physical ticks. Four neutral cues
(two cal, two held). Four trend×warning states; two direct-source panels:
same lexical family source reused for all queries (exact-source control),
versus two disjoint calibrated paraphrase families and two held novel
families. No retrieved M or teacher in an inference path; direct-source
diagnostic only. Evaluate calibration-centroid accuracy at each stage:
source 64D, mixed stimulus 64D, router, gate, spikes, Mesh, L5. Record
absolute and matched neutral-stock-subtracted physical vectors. Also
report within-four-state group-centering as a diagnostic only (uses all
four counterfactuals, unavailable to normal read). Raw input source is
independent of query; stock subtraction and centering must not be used
to claim a runtime algorithm. Fixed gains, no selecting winner on held.
Calibration means per state from both known neutral cues; distance tie
refused. Report 8 held per panel/gain/seed. Show physical state distinction
counts (exact distinct within query), held raw cross-lexical accuracy and
conditional actual spike/mesh first loss. Target diagnostic gate ≥6/8 on
both seeds for exact-source and independently ≥6/8 on novel source at
one fixed gain, but no promotion on this small panel.
