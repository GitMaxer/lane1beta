# Y83: ideal per-source dose DP fails cross-source forecast
Y79 uneven acquisition need motivates fixed-budget reallocation.
For actual current source probe q, scores s, source-proven target t,
historical native gain g, ideal isolated future score update:
s'=s+g||q||²(onehot(t)-softmax(s)). With zero cross-source credit
or dynamics this is own source's ideal same-norm progress; not
actual future native teacher, not a physical read. Evaluate 0/1/2
extra doses. Exact bounded per-context DP (nine sources, nine
lessons, cap2) maximizes source floor crossings, then deficit
reduction, then fewer unnecessary lessons on already above floor.
Four tests including exhaustive DP comparison.

Actual Y54 full W and 36 historical source features, same 18
candidate new-context source pairs as Y80. Both uniform and
independent per-source allocation predict 5 source floor crossings
in their own counterfactual. When applying the actual historical
rank-two source coupling forecast across the panel, uniform
new16/18 old13/18 utility+1.2366 with1 old floor drop;
DP new4/18 old4/18 utility−42.0592 with9 old floor drops.
This is negative evidence against optimizing independently
estimated local remaining lessons without cross-source coupling.
No actual new native update, no promotion. Preserve actual
source and old-margin joint constraints; focus Y78 native trust
and Y74 postwake admission rather than unqualified quotas.
