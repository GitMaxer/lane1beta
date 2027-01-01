# Y431 — actual branch-rank bottleneck and source-independent temporal resonant encoding

A separate true dendritic-tree seam; Y427's basal AMPA is added only **after** `DendriticTree.step`. Current DendriticTree projects a shared input into K=7 raw branch coordinates per column, then nonlinear cascade and per-neuron gates. In one tick this map cannot injectively represent arbitrary 128 real channels per column; at most rank 7 per column before nonlinear transformations. The logical full HKB four-coordinate field has 256 channels across two columns. For the predeclared eight possible facets of `bound_world` (four facets on each column, 16 coordinates/column), three ticks suffice for an explicit full-coordinate schedule; arbitrary 64-facet layout requires 19 ticks, not three. This is a geometric lower bound for this linear input seam, not a proof of native memory capacity.

## Proposed mechanism

For each branch select the largest positive existing masked afferent, independent of source, label, expected answer, and held performance. Let its existing synaptic weight be w_j>0. For nonnegative qualified factual channel a_j, add a_j*s/w_j on the assigned electrode/time-slot, where s is common across both columns and chosen to give total native x-input L1=.9. The original weights, mask and cascade are SHA-bound and revalidated. Unsupported field coordinates, absent positive afferents, stale maps and nonfinite/vanishing mass are refused. No HKB write or independent physical connection is invented. Same L1 is not equal AMPA conductance, charge or actual metabolic cost; the comparison is **within this afferent input seam** only.

For the native branch update V_next=(1-lambda)*V_prior+lambda*(60*n-70), recover n from actual voltage increments; invert the actual triangular cascade and tanh only if not saturated, subtract the measured stock afferent projection, then divide by the known common scale. This is an external forensic inverse conditioned on the stock afferent, map and time slot, **not** an autonomous decoder. Compare temporal against equal-L1 collapse (average across time) and time-roll sham, plus stock zero drive.

## Results on exact HMT14

Three independent freshly initialized owners 27601/27603/27607, real current HKB packets from 12 held sources each (36 total). Capture source-free stock native prep, 2 real host ticks/owner/run, exact runtime rollback. Replay each owner's actual native DendriticTree state and the captured stock afferent/apical/soma frames (repeat last capture for third replay tick). This is a component replay, not live causal organism evidence. Two deterministic runs, 12 actual host ticks and 1,728 detached DendriticTree steps, complete per-source records byte-equivalent as parsed values; compact `actual.json` and SHA256 of each raw archive. No native learning, no CA3 training, no native spike/mesh readout, no natural EOS claim. CPU Torch 2.9.1; 2/2 focused unit tests including stale map refusal.

| owner | temporal max absolute channel error | temporal RMSE | collapsed RMSE | rolled sham RMSE |
|---|---:|---:|---:|---:|
| 27601 | 2.4181e-5 | 2.7133e-6 | .0976563 | .166863 |
| 27603 | 2.4217e-5 | 2.9543e-6 | .1015644 | .171370 |
| 27607 | 4.5037e-5 | 4.7841e-6 | .1028998 | .176425 |

Across all three owners each active arm 12/12 exact-byte-distinct analog branch and somatically integrated conductance trajectories; stock 1/12. **All active arms are distinguishable; no temporal superiority from byte uniqueness alone.** The temporally specific inverse preserves factual coordinates, while collapsed and wrong-order control do not. Total delivered input L1 in all nonstock arms lies .899999978–.900000026 (FP32 storage). All arms zero plateau events. This suggests information can be kept through the branch membrane, not that it survives spikes or drives language. Next matched live post-CA3 branch test must measure real delivery, active-zone opportunities, downstream spikes/Mesh, physiology and EOS without extra forced ticks or answer information. Default-off.

## Primary research guiding the hypothesis (not evidence of implementation efficacy)

- [Polsky, Mel & Schiller, Computational subunits in thin dendrites of pyramidal cells (2004)](https://www.nature.com/articles/nn1253): spatially local nonlinear integration motivates retaining structured channels before summation.
- [Electrical Compartmentalization in Neurons (2019)](https://doi.org/10.1016/j.celrep.2019.01.074): contextual/shunting modulation can alter effective functional subunits; not an assumption of independent physical excitability in Ziwago.
- [Lovett-Barron et al., Regulation of neuronal input transformations by tunable dendritic inhibition (2012)](https://www.nature.com/articles/nn.3024): dendritic electrogenesis gating supports measuring spikes, not merely conductance.
- [Adenosine signalling to astrocytes coordinates brain metabolism and function (2024)](https://www.nature.com/articles/s41586-024-07611-w) and [neuronal adenosine release feedback inhibition (2012)](https://pubmed.ncbi.nlm.nih.gov/22421436/): distinguish metabolic regulation from learned route utility and avoid treating all ATP→ADO paths as one universal mechanism.

Reproduce with repository-root assets: `python -m experiments.knowledge_core_unification.yellow.y431.run --assets "$PWD" --out /tmp/y431.json`.
