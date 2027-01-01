# A33 · Learn context geometry without POS supervision

Real UD EWT train pinned d68e0612..., 4898 FIT types (>=8 measured
contexts), 498934 neighbour observations,33783 observed position-context
features; actual single-BPE IDs. Left/right offsets±1/±2, no POS or
dependency label in learning. SVD/phase superposition/random
projection all 64D, same point width (mixed numerical precision;
metadata sizes separately in results). Held labels only: EWT/GUM/PUD
dominant POS≥.8,≥2 actual occurrences, 1118/1273/1091 types.
Nearest other type same POS evaluation, not trained classifier and
POS not semantic meaning. 3 independent BPE seeds9701..9703, repeated
same corpora.
Mean macro nearest-category top1:
HMT token identity .1034; context count phase .4463; count random .4462;
PPMI phase .1859; PPMI random .1031; sparse PPMI .4301; PPMI-SVD .4575.
Context observations produce meaningful syntactic proximity; no robust
phase advantage over same-width random, PPMI random/phase poor. Strong
raw dense SVD slightly better, learned context geometry rather than
token identity. Point payload 256B FP32 design; actual basis/feature
metadata 8.65MB for phase/SVD, random array17.30MB, sparse baseline2.21MB.
