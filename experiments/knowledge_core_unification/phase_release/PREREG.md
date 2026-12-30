# Frontier 03.3.8 • prospective test for #93

Frozen before measuring. Base multidimensional e6b2d20d. The seven imported files
are byte-identical to #90 at 9e79d791. No runtime edits or existing checkpoint.
The plan and all implementation constants are fixed by the launch commit.

## Owners and trials

* Three new seeds 3701, 3709, 3719. Fresh Flat 4×256 CPU coincidence owners
  per seed and method, independent runners, one thread and 3.5 GiB / 3900 s guard.
  The paired legacy method is the aligned 03.3.7 teacher with an external cue.
* Reuse the sequential schedule of #90 in that seed order. Alice / David / Alice
  first, then the other person. Twelve waves per actor, four singles and four
  cross-location pairs per wave. 192 presentations, 480 supervised decisions
  including EOS per owner. Shared four answer words. No old actor after wave 12.
  Both sets of documentary sources available throughout. Same supervised traces
  and CA3 role addresses, different methods of injecting activity. Teacher-forced
  prefixes during training, free greedy generation during tests. No tuning.
* Midpoint 8 old-actor queries (form 2) and silence. At the end 8 singles,
  16 same-event AB/BA trials (four events × two forms × two orders), silence,
  4 duplicate A questions and 4 equal-output B→A across distinct events.
  Each doubled answer tuple, form 2 and form 3 withheld. Shared single/pair
  prefixes. No target tokens visible in questions. Maximum three physical
  decisions, including EOS, one recovery allowed. No later stop inferred.
* Each field owner receives the same 33 question panel in nine arms. Live reads
  fixed 64×64 paired carriers at the temporal codec input. It never gets task,
  length, final marker, prefix IDs, target IDs, EOS, logits or correctness.
  One update per committed prefix advance. Global depletes all channels equally,
  clock uses unit feedback, hold sustains the previous drive, sham rotates off
  hold at live angle in a fixed random orthogonal tangent, attenuate reduces
  held amplitude, raw leaves the mixture alone. These arms and external suppress
  the direct apical hint. Only external supplies a pause direction by clause
  count. Stock is unmodified inference. Legacy arms are aligned release,
  hold, unforced and stock. Compare arms within the same restored owner.
* Also test identical AB prompts with B revoked and A singles unchanged (8),
  unknown and contradictory source vs raw (4). Total incl. midpoint 318
  field and 141 legacy responses per seed. Repeat first probe in each block
  for integrity outside denominators. Disclose all failures and restarts.

## Decisions

Primary unit = one event and wording with **both orders** exactly right,
including selected EOS (8 per seed). Require live strictly above both stock
and sham on the same ≥2 seeds and no decrease on the third. For both
comparators on each seed preserve every previously exact single, silence
and legitimate repeat, with no increase in early EOS across the 33 trials.
Also publish losses versus hold, legacy and at midpoint, all-query exact,
word prefixes, early stops, extras, repetitions, eventless decisions,
physical prefix differences and update counts. Do not select by good prefix.
Require actual eventful decisions and learned_eos for exact success.
No extrapolation to unseen vocabularies or production training.

A fixed-size input still exposes multiplicity through coherence and literal
onsets. Report revocation and equal-output controls separately. If clock
matches live, no necessity of physical feedback is established. If gain
is position-predictive, do not claim independent learning of length.
The field parameters are hand set. Only the native decision is learned.
