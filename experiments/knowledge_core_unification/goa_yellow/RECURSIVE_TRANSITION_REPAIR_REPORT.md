# Current grounded regular-grammar transition repair (experimental, default off)

## Mechanism and correctness scope

The existing full old-tree re-grounding and exact unchanged-slot gate cannot
skip path construction after relevant changes. This optional right-linear
operator retains only bounded process-local transition shapes (ordered
logical hop keys and complete demanded endpoint-set signatures, including
empty slots). No old observed fact ID, source receipt, support claim, or Map
object is retained. The complete current caller catalogue, typing and fit
pins are freshly admitted; guards freshly tested. All old reachability and
accepting outputs are discarded. Rooted product reachability is rederived
from the actual current query root, with actual current observed terminal
seeds. An old path shape is reused only after every prior demanded logical
slot is freshly read and unchanged; current receipts are reconstructed from
these actual rows. Changed/new paths recompute their own current closure.
Every result, including unknown, receives the existing independent complete
current ranked proof + closure certificate. Revoked or stale fit, functional
guard conflict, invalid owner/handle or insufficient work refuses; no partial
answer. A new handle appears only after current certificate. Handles are
bounded, weak process-local, nonserializable; not a new HKB store.

DRed/B/F motivate grounded maintenance after retractions: [Motik et al.,
AAAI 2015](https://www.cs.ox.ac.uk/people/ian.horrocks/Publications/download/2015/MNPH15b.pdf)
explain why simple support counts do not generally handle recursive cycles
and why alternate derivations matter. [Hu, Motik and Horrocks, AAAI
2018](https://arxiv.org/abs/1711.03987) improve global materialization
maintenance. Our operator is **not** their general DRed or B/F algorithm:
it conservatively overdeletes the query-local derived root closure and
retains only revalidated regular-prefix transition shapes. This avoids
recursive self-support and leaves all global HKB semantics unchanged.

V1 stores each transition independently. V2 stores a single endpoint-set
signature per actual slot, checks each once per current snapshot, and
retains only multi-hop prefixes. V3 optionally retains a prefix only if
its actual previously observed path-expansion state count is at least eight
times its endpoint count (predeclared prospective ratio). This is a
cost heuristic, not learned routing or empirical fact confidence. All
current admission, capture/retention, current lookup/revalidation, ranked
proof construction, independent verifier and caller-pin overhead are
metered; cap misses are retained. The old all-transition mode is a negative
control and the new ratio remains optional.

## Actual independent finite closure oracle panels

* V1: twelve fresh narrow/typed complex right-linear sequences, 204 snapshots
  (192 revisions). All complete and exact, zero unsafe results. All-transition
  repair never beats strongest cold on the 192 warm revisions. Narrow median
  repair/strong-cold 2.460; complex 1.545. Equal pooled caps 4K/16K/65K:
  repair 17/79/144 versus strongest cold 32/96/176 of192. Strongest cold
  narrow linear specialization is included when grammar qualifies. Preserve
  this negative, not activation.
* V2: twelve independent width/density sequences, 96 snapshots. All
  methods 88 complete, eight very dense cases cap-limited (including cold).
  Zero oracle errors. Paired warm 77:28 V2 wins; median V2/cold 1.091,
  aggregate all-cases 8,160,265 vs 8,148,782. Dense multi-hop families
  median .929/.914/.777/.815, all 28 warm wins. At 262144 units V2
  completed75 vs cold70 of84 revisions; lower caps ties, 524288 ties.
  All-transition mode negative (15,849,603 work total).
* V3: another independent fresh topology suite, 12 sequences/96 snapshots,
  all 88 complete each and zero oracle errors or unsafe partial output.
  Paired77 warm:28 ratio-mode wins; median1.036, aggregate warm
  5,052,880 vs strongest exact cold 5,708,847 (-11.49%). Including all
  cold captures and dense fail-closed cases: 7,738,165 vs 7,814,242
  (-0.97%); V2 8,028,886 on this fresh suite. Low-density regimes retain
  no expensive shape and still incur 1.5–5% median overhead. Qualified
  dense multi-hop families median .898/.922/.775/.854. Equal caps
  16384/65536/262144/524288 ratio and cold both 28/49/77/77 of84:
  no transfer gain in completion. Same input budget, no inference gain.
* 8 opt-in actual pinned HKB tests include deletion of last true grounding
  in an otherwise legal cycle (unknown), survival with alternate grounding,
  insertion, changed/contradictory guard, stale fit, source-only corroboration
  with freshly rebuilt current receipts, current typed multi-hop dirty
  closure, invalid handle and exact bounded refusal. All pass.

Recommendation: strongest current cold linear/regular remains default.
V3 evidence is enough to retain a **detached optional experiment** for
expensive repeated multi-hop prefixes under current external revisions,
but not activate a persistent cache or general policy. The median mixed
regime is worse, overhead in small structures and no transfer completion
gain remain important. This is query-local transition construction reuse,
not autonomous HKB acquisition or proof authority, and not a production
runtime change.
