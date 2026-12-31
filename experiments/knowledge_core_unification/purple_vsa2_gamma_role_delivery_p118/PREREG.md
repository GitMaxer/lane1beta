# P118 — phase-multiplexed physical delivery of existing role blocks

P112 and P116 address direct-source mixture readout, while P113/P114/P115
qualify structural candidate inputs. Instead of making the 64D instantaneous
bottleneck wider, test whether serializing the actual separate observed
role vectors through the existing native gamma time-to-first-spike codec
preserves physical distinctions across active/passive paraphrases.
No semantic facts, no native modifications, no token/logit injection.

Two fresh frozen Flat CPU seeds 10341/10343. Two fixed pairs of entities.
Same known predicate "helped", independently attested span/orientation
(active versus passive). Fit evaluator on two active forms; held two
passive forms, both actor directions. Shared predicate span obtained
from the actual BPE sequence, separately encoded along with agent/patient.
Existing gamma slots 0(agent),1(action),2(object) encoded in one raster,
decode with full expected masks. All emitted vectors normalized; every
arm gets 8 actual ticks and norm 1/tick. Same-owner exact state/RNG restore.

Arms:
- stock native full clause stimulus, repeat 8;
- static strongest role-separated comparator: two fixed coordinate
  permutations of decoded agent and patient plus action, repeat 8;
- ordered role time division: [action,agent,action,patient] ×2;
- surface time division: identical action and identity slot vectors,
  present first-mentioned then second-mentioned, same energy, same multiset,
  no semantic orientation (matched timing control). On active fit, both
  temporal arms must be bitwise equivalent; passive held changes order.
- timing-shuffle control: same ordered exact vectors, replace alternation
  by [agent,agent,action,action,patient,patient,action,action]; equal
  multiset and energy, different ordering. Not a whole-Gram sham and
  not a semantic-specific random permutation claim.

Each arm's independent calibration nearest centroid evaluated on held
passive A/B direction (8 held reads/seed); separate trajectory-based and
integrated evaluation across physical router/gate/spikes/Mesh/L5,
plus native full source analog vs raster decoded slot distances.
For every exact A/B swap, report whether trajectory and integrated state
differ; no inference authority or learned semantics. Temporal arms use
the same physical interface, fixed schedule, no adaptive held tuning.
Reference alternative failure is informative. Gate for followup (not
production): temporal ordered trajectory Mesh ≥6/8 on each seed and beats static
and surface by ≥2 on each seed, spike trajectory ≥6/8 each seed; exact rollback,
source receipts and equal ticks/norm. Otherwise NO-GO. This is only
within already observed entity identities, not unseen names or learned
speech.

Implementation clarification before physical measurement: Flat's *current*
temporal codec has only 1 gamma slot (81 bins). First initialization
correctly refused three slots, zero physical ticks. Use a detached instance
of the very same native class at the six-slot/20-bin configuration of
the existing organism_core ContentFormComposer. Do not mutate Flat or
claim its stock input currently uses all six slots. Test is an opt-in
delivery experiment, not evidence that Flat already has a six-slot ingress.
