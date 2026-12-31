# P142 — existing native projector optimizer and representation protection

P138 showed actual eventful SLL features support held phase/content
diagnostic separation, but native learned readout collapses EOS.
Shared native rule already provides projector_optimizer="rmsprop"
(per-column gradient EMA intended to limit frequent token dominance)
and SLL representation_updates_enabled / mesh_synapse_updates_enabled
flags. Test these *existing* mechanisms rather than inventing score
patches. Exact P132 corpus, controlled seeds10481/10487, initial
state/RNG, teaching schedule, native module scope, full vocab and
free generation. Compare published exact replicated P132 stock SGD
(no intervention) against three new matched arms: RMSProp native
defaults; SGD with SLL encoder/router representation and mesh
synapse updates frozen (not all possible apical/cortical updates);
RMSProp plus same protection. Projector updates remain enabled,
no EOS masking, no gain tuning, no custom optimizer.
Report actual learning event/updates, applied W/encoder/mesh deltas,
full original qualification, EOS and content, final learned column
norms descriptive only. Both seeds each arm, complete all.
Old/new acquisition gates identical P132, no promotion for partial
gain. No raw state publication, no runtime source modification.
