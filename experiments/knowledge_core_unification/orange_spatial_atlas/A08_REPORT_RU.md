# A08 · Direct retrieval gate: negative transfer control HAPT

A07 improved held pairwise metric RMSE. Does that establish exact
nearest-neighbour transfer? New split seeds 7801..7812, same pinned UCI HAPT
29 participants/174 events (not independent populations). Participant
disjoint FIT/CAL/HELD as A07; held-to-held retrieval excludes all
same-participant observations. Each split 60 held queries; oracle nearest
full raw trajectory; score only candidate ranking. Model learns pairwise
metric on FIT, CAL-only weight selection, then fixed grid confidence
margin must produce >=8 CAL issues at >=60% correct. This is empirical
gate not source authorization; failures counted.

| method (720 queries unless noted) | top1 | top5 | mean raw squared-distance regret | gate correct / issued |
|---|---:|---:|---:|---:|
|raw5|.3153|.7542|.09660|0/0|
|raw fitted (600, 10 admitted models)|.3183|.7533|.08508|1/1|
|local uniform|.3375|.7847|.07190|8/16|
|local guarded|.3236|.7750|.07978|3/6|
|bridge guarded|.3375|.7889|.07800|3/8|
|dense uniform|.2917|.7597|.07429|17/36|
|dense guarded|.3153|.7792|.06793|1/4|

Dense guarded lowers average distance regret but no robust top1 win
relative to local uniform. Even best empirical gate fails transfer;
bridge guarded 3/8, dense guarded 1/4. **Do not use the similarity or
confidence margin as a source identity or native execution permission.**
The five physical summaries lose true trajectory distinctions, so
extension must add independently observed information or use source
receipt rather than inflate current representation. Next: qualify
expansion from source, comparison with data dimensionality and actual
HMT/Blue controls; sequence and local rotor composition.
Reproduce same as A07, module benchmark_hapt_retrieval. 16/16 Atlas tests.
