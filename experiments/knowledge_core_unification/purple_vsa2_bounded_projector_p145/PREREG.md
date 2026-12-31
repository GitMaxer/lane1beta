# P145 — norm-bounded native RMSProp projector credit

P142 existing native RMSProp at lr=.1 yielded ~60× actual rank-one
W step sum versus SGD and did not qualify acquisition. Retain the
existing native adaptive per-column direction, but bound its total
update norm by corresponding SGD update norm *per actual event*.
Preview native RMS EMA exactly without mutation using same error,
features, dtype and decay; gain scale min(1, ||error|| /
||RMS_scaled_error||). Existing native _update_projector consumes
actual forward credit, updates its EMA once, performs the rank-one
step, and returns real rounded norm. No change to native features,
target/error, logits, vocab or EOS selection. Verify preview EMA
bitwise, actual raw update <= stock bound, no weight_decay in this
isolated matched experiment. This is a research-only process-local
projector wrapper. Same SLL encoder/router & mesh freeze as P142
to isolate W (apical paths not all frozen).

Controlled exposed seeds10481/10487 bounded vs published P142
SGD freeze and native RMSfreeze. Fresh independent seeds10561/10567
paired SGD freeze vs bounded. Exact P132 corpus/trainer, no held
tuning, all six runs, real training and readout. Old/new qualification
same P132; report actual step scale/bounds, update norm, eventless,
full-vocab native onset/EOS and free selection. If partial gain,
not runtime/default. No raw state publication. Unit check norm/
EMA/direction exact against existing native rule.
