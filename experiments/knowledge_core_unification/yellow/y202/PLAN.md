# Y202 physical read block attribution at source-matched native trajectories
Y188/Y196 actual equal-input teacher features differ; Y200 frozen
teacher dynamics fail to predict actual native order effect. Identify
which *observed* coincidence-v1 blocks carry the physical-read contribution.
Native coincidence_sll layout (64 afferent,64 history,256 transition/role
binding,128 mesh population,4 rate). No model/retraining/change to
representation. Compare actual held first feature vectors and actual
teacher516 same-source scored vectors from qualified stock/sorted (two
seeds), plus forward/reverse on known seed. Match exact current source
Q, W0, held target identity and original case order. At each original
endpoint W (stock/other), compute exact detached FP64 per-block linear
score change and all32 block subsets margin. Shapley allocation across
the five native blocks; source/held labels are only retrospective
evaluation, never selection or runtime authority. Mixed vectors are
mathematical hybrids, not physically achievable states; no causal claim
or speech proof. Preserve endpoint exact winners and quantify
reconstruction rounding. Report directions that deserve a future
native matched control; no live hook.
