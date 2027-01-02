# Stage47 — native GPU acquisition completes first wave and finds a new post-imprint device boundary
Actual FREE Tesla T4, initial untrained fixed1979 Flat owner moved to GPU
before training, exact initial W/dense/sparse/clock hashes. Actual public
source94537640, native runtime c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a.
Three proven transient inference fixes installed in disposable process.
**GPU-native wave1 actually completed 120 physical training ticks,
24/24 token updates** (17.99s wave wall). Wave2 fails before advancing its
first physical tick, stops with no acquired full owner/free-panel claim.
Actual traceback in patched `clean_up_stimulus_in_ca3_attractor` line41:
`sims = turn_relevance * salience_gate` CPU/CUDA mismatch. Source mapping
from precisely generated patch function: native `ReadoutBanks._imprint_ca3_pole`
creates `w_ca3_salience` via torch.tensor with no explicit device on
initial pole allocation, and subsequent concatenation also defaults CPU;
it is not among designated CPU-backed metadata retained by Flat.to.
Thus likely newly imprinted salience CPU vs CUDA relevance, unlike CPU-trained
owner moved after acquisition where salience already moved. This attribution
is source-supported but actual device values not yet recorded; next bounded
GPU test instrument device state at wave1 end and apply only justified
source allocation or transient boundary fix. No silent CPU fallback,
no further training in failed owner.

Actual 120 GPU physical train ticks/24 updates, 0 free/eval, 0 partial
wave2 ticks. Guard exit0 terminal diagnostic, child67.02s, T4 peak194.84MiB.
Raw receipt SHA verified; own disposable runtime deleted, active0.
No production/main change. Inference parity Stage40 distinct from native
GPU-training functionality, which is not yet fully qualified.
