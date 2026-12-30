# P39 — A144 failure is missing zonal proposals, not total Mesh silence
Actual repeat of exposed P37 seed2963 context/dose, 2,048 physical
ticks, 263 scored SLL updates, 56 native free calls. All six
training wave receipts and five native held/reference panels
exactly match P37. 5 focused scalar-accounting tests pass.
Both A6 first-window paths have identical 16/16 scalar receipts.

| Native first-token windows | Stock first | Cap1 first | Cap1 continuation |
|---|---:|---:|---:|
| Actual physical ticks | 64 | 64 | 64 |
| Eventful windows | 0/16 | 0/16 | 16/16 |
| Mesh cell-tick observations | 16384 | 16384 | 16384 |
| Positive Mesh cell-ticks | 16384 | 16384 | 16384 |
| Zonal proposals | 0 | 0 | 5762 |
| Final zonal source | 0 | 0 | 5474 |
| Somatic down-phase fraction before | 0 | 0 | 0 |
| Somatic refractory fraction before | 0 | 0 | 0 |
| Somatic ATP >= configured up-threshold before | 100% | 100% | 100% |
| Mean somatic ATP before | .823179 | .823179 | .823033 |

Somatic accounting sums 1024 cells per observed query/window;
these are repeated observations, not independent animals/neurons.
Mean ATP declined rather than rose across recovery; no evidence
here that an ATP-starved or down-phase population becomes eligible.
Recurrence-only Mesh activity persists at first, but no actual
zonal candidate wins even at the proposal stage. Continuation
without a new token onset restores actual zonal sources and
8/16 exact content+learned EOS, first-eventful 16/16. All 32
native recovered positions eventful; no paired contexts fully
correct. Whole-call cost 96→224 ticks. Combined positive summary
is Mesh activity (not a count of physical cortical spikes).
The exposed state was observed, not independent. Correlation is
not proof that no intracellular mechanism contributes. Current
data rule out whole-Mesh silence, observed somatic ATP eligibility
failure, down-phase latch, and refractory-at-window-boundary as
the sufficient explanation in this one state. Next localize actual
`ZoneEventFrame.spikes_by_zone` and `zone_weights` at each tick
before `synaptic_mesh.integrate`; positivity of the recurrent
combined output does not demonstrate zonal spiking. Then qualify
only source-bound event latency improvements against equal-tick
controls, not post-Mesh logit bypass. No runtime/default activation.
