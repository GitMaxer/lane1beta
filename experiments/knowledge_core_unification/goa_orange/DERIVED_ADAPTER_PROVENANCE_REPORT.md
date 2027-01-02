# Derived Orange adapter provenance hardening (parallel to central v2)

N17 discovered that historical Point.wire bound a packet key without
its full associated Frame.wire hash, and central ranked namespace
preflight needed tightening. Core cross_space/ranked changes are owned
by root; this patch only updates derived adapters.

- Exact scoped comparison helper binds every canonical packet/full
  frame pair, each point's exact evidence association, coordinates,
  scoped specification, refusal list and region receipt set. Equality
  compares actual canonical bytes; SHA digests separately bind scope.
- ConsensusMap v2 explicitly stores atlas namespace. Current robust
  projection checks owner/atlas/map namespace before reads and
  compares exact re-extracted source/target regions, not packet-only
  digests. Witness path inherits this and refuses foreign namespace
  before any target witness read.
- Ranked cold capsule v2 (GOARANK2) validates exact manifest point
  associations at dump, exact region digest and every frame hash on
  authoritative restore; legacy v1 envelope refused before reads.
  Established same-namespace exact current cold reconstruction
  remains valid, after complete FIT/CAL recomputation, not copied
  source authority.
- Influence/stable v2 certificates check exact owner/atlas namespace
  and in-process owner identity before reads. Independent CAL
  current frames are matched by exact byte manifest and explicit
  exact CAL SHA, then full numeric certificate reconstructed. These
  in-process certificates cannot be pickled or reused after cold
  owner restore; a fresh complete certification is required. No
  cached factual permission, no native authority.
- CSA17 rank obstruction and CSA18 real descriptor experiment are
  detached numeric proofs/benchmarks, not HKB authority and not
  direct source authorization paths. Numeric algorithms unchanged.

Historical v1 report/map digests and artifacts remain research
evidence, not v2 authority. Historical fitted numbers can be
recomputed from current sources, never grandfathered as proof.
Current compression/runtime costs may differ from historical v1
measurements because of stronger provenance; no inherited latency
claim for v2 capsules/certificates.

Three additional adapter tests exercise same-packet forged point frame
association even when the underlying region receipts remain real;
consensus/witness refusal, capsule dump refusal, influence/stable CAL
refusal, explicit foreign namespace zero reads, legacy cold capsule
zero reads, same-namespace current cold reconstruction, in-process
owner restore refusal and fresh recertification. Existing 45 focused
tests passed in the local checkout (including new tests), independent
of the central patch. Central v2 integration rerun required in root.
