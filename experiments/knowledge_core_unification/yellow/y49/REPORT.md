# Y49: exact scalar local-credit feasibility and STOP-gain conflict
Y46 adaptive local objective proposed 22 zero steps, all STOP, on
actual evolving frozen training-probe scores. Before attempting
native scalar gain intervention, determine whether preserving old
positive margins and a minimum current teaching dose are compatible.
For prior actual target y_i and any rival r, with baseline
m_ir = s_i,y_i - s_i,r and represented actual projected native update
d_ir = delta_s_i,y_i - delta_s_i,r, enforce
m_ir + alpha d_ir >= f_i. Require only previously positive full
candidate margin m_i=min_r m_ir>0. If d_ir<0, exact scalar cap is
(m_ir-f_i)/(-d_ir); intersect all bounds and [0,1]. Zero is feasible.
Floor choices: min(m_i,.05), fraction .8m_i (allow 20% slack),
or noncrossing f_i=0. Exact actual frozen geometry, not future
physiological event, native update or W fit.

Across six actual audited Y36 owner archives, 123 real represented
native scored rehearsal updates (actual per-step historical W and
projected feature; independently reconstructed 50,257-way CE SHA):

| Reserve | At least quarter gain feasible /123 | At least half /123 | Forced zero |
|---|---:|---:|---:|
| min(m,.05) |72|67|47|
| 80% of original positive margin |91|78|0|
| No crossing (zero floor) |113|103|0|

Strict min(m,.05) floor often forbids any gain because a fragile
positive margin below .05 admits no decrease; this is a concrete
mathematical reason not to apply a blanket hard guard. Fractional
reserve allows some current learning without sacrificing all positive
margin robustness, but 32 steps still cannot support quarter gain.
No-crossing has 10 such conflicts; it provides no positive reserve.
None certifies held expression or physiological STOP availability.
Do not silently choose alpha=0 if minimum current dose incompatible;
record conflict, revisit source or representation in a later actual
native experiment. Pure scalar direction preserves existing rank-one
credit geometry; Y23 directional guards are separate.
Independent direct inequality bisection 369 checks agrees with
analytic cap max abs error8.33e-16; three contract tests pass.
No native activation.
