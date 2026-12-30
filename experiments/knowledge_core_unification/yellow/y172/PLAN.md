# Y172 rival-specific FP32 certificate tightening
Y161/Y171 one actual 3809 held wrapper selected source codec
empirically preserves winner but global scalar bound fails.
Do not optimize source codec/held labels. Keep same source-only
packed records and actual candidate score, tighten conservative
bound by each actual rival column norm rather than global max.
For remaining uncertain rivals, bound common feature perturbation
by ||W_w-W_j|| instead of sum norm, preserving separate CPU
FP32 dot rounding sum. Exact full rival decision, no approximation
or assuming truth. Limit tighter norm computation to <=128
ambiguous rivals, otherwise refuse. Prove against all actual
uncompressed native observed FP32 score margins, 72 held reads
and exact W from Y143/Y161, no live hook. If previously
uncertified case still fails, preserve conservative refusal.
