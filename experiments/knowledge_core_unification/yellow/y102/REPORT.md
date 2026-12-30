# Y102: exact held read-state versus projector effect after Y86 rehearsal

Post-hoc localization only, no held feature used for training or
candidate selection. Independently reconstruct actual common-time
full W0 from chunks and W1 from 21 actual native rank-one updates
per owner; validate exact raw W hashes, original native CE errors,
and every scored native writer receipt. Read actual first-token
516-D feature at decoder event with rank logical SHA join. Match
the actual authorized source row to recovered current training
source feature and target. Calculate full50,257 rival scores at
(W0,H0),(W0,H1),(W1,H0),(W1,H1) for all36 held cases in each arm.
Physical H1 can depend on W1 and owner state: counterfactual
decomposition diagnoses, does not identify a causal intervention.
Maximum observed score reconstruction error2.92e-6.

At common-time B, all36 source-probe and held first-target margin
signs agree; mean same-row source/held read cosine .999938,
minimum .999695, max absolute margin difference .024434.
Current source probes are high-quality transfer features at that
specific owner/time, but no guarantee after rehearsal.

| Arm | First-token B→final correct | Lost prior positives | Of losses: W-only negative | H-only negative | Frozen source still positive | Mean abs weight effect | Mean abs read effect |
|---|---:|---:|---:|---:|---:|---:|---:|
| Stock |26→22|5|4|2|1|.2382|.0720|
| Teacher trust |26→23|5|2|3|3|.1969|.0721|
| Read aligned |26→25|5|2|3|3|.2035|.0683|

Counters overlap, not disjoint. Symmetric two-order effects:
weight=0.5[(m10-m00)+(m11-m01)],
read=0.5[(m01-m00)+(m11-m10)], sum exactly m11-m00.
All108 final held features changed SHA; mean pre/post cosine
.9913–.9916. First-token correctness exactly matches full
speech correctness in this cohort. Read alignment recovers four
B errors rather than one stock, but still loses five prior
positives. Three lost cases in both protected arms retain
positive frozen original source margin around .05: physical
read drift plus W changes jointly cross zero. Two frozen-source
losses despite ONSET-only guard motivate exact STOP/ONSET
trajectory localization next. No use of held-derived direction,
no runtime change, no universal robustness claim.
