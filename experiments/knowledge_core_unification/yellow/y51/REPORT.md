# Y51: exact complete four-tensor CA3 writer bank compression
Y50 archived exact pole+SDR matrices; extend to source-addressed
salience and SDR-column usage, the other two actual tensors in
native PilotScope Bank.digest. Actual usage reconstructs from the
recorded original training stimulus and response token IDs via pinned
native hash SDR arithmetic: usage initialized at one, +.25 on each
nonzero bi-SDR column per actual write. Verification uses **actual
relation_ca3_write Bank.digest**, not separate ca3_write observer
data-tree digest. Initial mismatch from confusing these two digest
formats corrected before any conclusion; all real source/pole pairs
join exact. At every write compare native recorded full four-tensor
before and after hash, not merely final rows or estimated bytes.

Six independently qualified actual Y24/Y34/Y36 owner archives,
436 final rows, 892 actual writes, **1784/1784 exact whole four-tensor
bank hashes** on replay. Separate native Bank/ReadoutMath reference
independently reconstructs exact salience, usage, SDR and pole arrays,
and compares all encoded/restored final numeric bytes. Sparse usage
delta from original unit baseline: exact quarter increments, 54–75
columns used of 2048 per owner. Store index+uint16 count, raw FP32
fallback for incompatible arbitrary usage; include all original
float saliences and final native bank digest. No hidden approximation.

| Actual archived bank | Dense entire four tensors | Packed entire four tensors |
|---|---:|---:|
| Q10 frame10 3671 |937912|19335|
| Q10 reuse8 3671 |937912|17087|
| Q8 3319 |616736|11631|
| Q8 3343 |616736|11639|
| Q8 3719 benefit |312464|6985|
| Q8 3733 benefit |312464|6945|
| Total |3,734,224|73,622|

**98.028% reduction (50.72×)** for the exact four-tensor native
CA3 writer bank, including Y50 stable source key and integrity hashes.
Four corruption/edge tests, independent actual native full-bank
reconstruction passes. Sparse storage is appropriate for persistence
or bounded derived cold bank; no claim it presently speeds whole
organism or improves semantic acquisition. Existing trace tensors,
w_episode_trace_len, links, source/fact receipts and whole native
owner/checkpoint state remain separate. Restoring numeric bank
cannot itself confer source authority. Next: actual dense restore
read parity and source-qualified sparse IDF scoring only after
strict score/admission invariants. No live runtime/default changes.
