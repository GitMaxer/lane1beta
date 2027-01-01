# Y586 — Best-first refined-bound exact scheduling

Y578's sequential two-stage scheduler can perform an expensive positive
preview before the next candidate's stock probe reveals a better exact
key. Maintain a min-heap of fixed candidate lower bounds instead. Initial
stock lower key uses tonic0; actual same-current stock comparator either
refuses, directly gives actual zero-tonic result, or refines the key to
its exact prescribed positive charge. Reinsert the positive stage. The
least current bound is always processed first. A qualified actual result
has exactly its popped key, so every remaining queued bound is dominated;
skip only unexecuted stages, never claim they are infeasible. A selected
actual candidate still requires separate committed native parity.

Each stock candidate with initial key below the final qualified key
must be probed; an exact refined positive key below the final key must
be previewed or could hide a better qualification. Strict unique
lexicographic keys make the first qualifying popped key globally optimal.
If no candidate qualifies, all necessary stages are executed. This uses
no source labels, predictions, persistent learned tensors or future
observations. 500 fixed-seed synthetic exhaustive panels agree with
independent exhaustive optimum and Y578, same stock-probe count and no
more active previews, plus explicit example of improved active pruning.

Actual independently audited exhaustive Y574 raw archives, no new native
computations: 118/118 selected identities and actual raw SHA reproduced,
13 stock and 7 active computations forecast skipped vs 13 and 5 for
Y578/Y580. Predicted 266→246 speculative instead of actual verified Y580
266→248; only two additional expected savings on this small cohort, not
worth claiming speed or new native efficacy. Native replay not done;
remain detached/default-off. No external raw source/model bytes.
