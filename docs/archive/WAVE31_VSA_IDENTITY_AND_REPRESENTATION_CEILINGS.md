# Wave31 — sensory identity and role representation ceilings

Baseline `7a83444de87432a255976c8f5a8f0bf7ce8a1986`. Offline diagnostic only,
no native source changes, weights, data, checkpoint, seed changes or GPU run.

## 1. Conditional defect: unordered fallback bins discard claimed injectivity

`ziwago/core/sdr.py:_unresolved_token_bins` claims to encode the base-M digits
of unresolved token IDs injectively. Module 0 contains a reserved tag absent
from base/complete compositions. Other modules contain the corresponding
digit and deterministic filler bins. The final `_bins_to_sdr` uses binary
scatter, which discards the first-bin versus filler position.

For default geometry (8 modules, 256 bins, 5 active per module), IDs t and
t+256 have the same low digit and identical initial filler starts across
all modules because the filler formula is modulo 256. Only the next digit
changes (unless carrying). Suppose both differing digits land in the same
first five consecutive cyclic filler bins. Inserting either digit first, then
adding the other earliest four bins, produces exactly the same unordered set.
This collision survives scatter, independent of encoder seed and projection
weights.

Actual native CPU source reproduction on an incomplete synthetic vocabulary:
IDs **2127, 2383, 2639, 2895** are unresolved; module 2 ordered bins for
2127 and 2383 are respectively [8,7,9,10,11] and [9,7,8,10,11].
Exact binary SDR, actual 64-D projections and native SLL initializer columns
are equal for all four. This contradicts the documented general fallback
injectivity guarantee but not every tokenizer's actual identity coverage.

Exhaustive **forced-unresolved stress** on all 48,209 nonbase IDs 2048..50256
through actual native fallback method: **190 groups, 940 aliased IDs,
750 lost distinct identities, largest group 5**. About 11.65 s isolated
on CPU. Do not equate this stress scope with actual GPT-2 BPE routing.

### Crucial reference control: actual GPT-2 does not exercise the collision

Public [openai-community/gpt2](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e)
reference files:
- revision `607a30d783dfa663caf39e06633721c8d4cfcd7e`
- vocab SHA-256 `196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783`
- merges SHA-256 `1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5`
- native combined tokenizer SHA-256 `d16567cd4d433cc4f5ae8a566e04c9d0f1959e2ca6d43706712a2dad66ba09f5` (same identity previously pinned for the native corpus; not a new inspection of G3).

Actual fresh native default-geometry encoder (declared reference seed 19,
not G3): all 50,257 IDs scanned. Only ID 50256 (EOS) takes unresolved
fallback. **Zero exact raw binary SDR collisions; zero pooled initializer
integer histogram collisions** for all 50,257. CPU actual-route scan
≈66.86 s after forced stress. These results rule out the hypothesized
fallback-fallback collision **for this reference**, not for an unknown,
modified, or damaged tokenizer. The actual living checkpoint's token registry,
base bin table, and tokenizer SHA are not available in this diagnostic.

Cold BPE isn't synonymous with unresolved encoding. Flat.encode_text
tokenizes the piece; an uncached token in Flat.get_vec64 calls
project_token_to_cortex. Only _token_bins with any unresolved leaf ≥ n_base
chooses fallback. Learnable SLL vocabulary registration calls the encoder's
native token-code provider, initializes with token-specific pooled code,
and thereafter updates columns. A cold ordinary resolved piece does not
exercise fallback just because the BPE memo cache was empty.

This finding is a conditional defensive problem, not evidence that G3's
current language generation failure is caused by fallback collision.
Do not mask tokens or relabel them. A paused exact-G3 audit of the
actual tokenizer, encoder and registered token IDs is the next step only
if separately authorized.

### A mathematically injective future fallback candidate

Maintain fixed module-0 namespace tag; encode identity in a single remaining
module with exact k-of-M subset ranking. For k=5,M=256 there are
`C(256,5)=8,809,549,056` unordered subsets (enough for every ID).
Colexicographic rank of sorted subset s_1<...<s_k is
`R=Σ_(i=1)^k C(s_i,i)` and greedy unranking is its inverse. Compose token ID
with an affine bijection modulo C(M,k), choose multiplier coprime to capacity,
to spread adjacent IDs before unrank. This proves raw code injectivity within
the explicitly supported ID range without ordered digit tricks. Tests check
full small code space and all 48,209 nonbase IDs for one proposed module.
It does not prove desirable semantic distance or pooled readout separation.

Do NOT silently replace the existing fallback. Such a change would alter
VSA coordinate identity/slot contracts for any affected token. It needs a
named new encoder version, exact old/new identity and collision report,
manifest and migration audit, old knowledge retention, compatibility and
native slot warmup verification. No candidate code is enabled in the organism.

Primary context: [Frady, Kleyko & Sommer, Variable Binding for Sparse
Distributed Representations](https://arxiv.org/abs/2009.06734);
[Pence, Yamada & Singh, ICML 2026](https://proceedings.mlr.press/v306/pence26a.html)
uses orthogonal subspace carving to preserve role/structure fidelity under
bounded storage. Neither validates Lane1's encoder or replacement.

## 2. Rank ceiling of the optional role-binding gate

Observed in coincidence_sll.py:322–347, external reference parity in
trace_role_geometry.py: optional role input x in R^(8×256) is pooled across
modules by P, multiplied by fixed nonnegative observed Mesh support s, and
normalized if nonzero. P = [I I ... I] has rank 256 and kernel dimension 1792.
The fixed-support unnormalized block is D_s Px, rank ≤ number of nonzero
support coordinates S. For nonzero c = D_s Px and normalized y=c/||c||, the
Jacobian is `(I−yyᵀ)D_s P/||c||`, with rank at most S−1.
Silent event gives zero features; at the epsilon threshold the smooth
local derivative argument is inapplicable.

Exact CPU fixture: two distinct sparse 8×256 code arrays obtained by module
permutation have the same pooled sum. With matched base features, support
and event gate, the actual external parity implementation returns identical
516 read vectors; token-code initializer columns are also exactly equal.
The 256 binding coordinates cannot encode a distinction erased by this
pooling alone. Other coordinates, raw Cortex afferents, recurrent dynamics,
and changed physical Mesh support may still distinguish the original
utterances. This is NOT a full native generation impossibility certificate.

Additional observed lossy boundary: TRACE-FIRST annotated-input arm
`_encode_annotation` forms span codes by componentwise max across token
SDRs, then `role_trace` k-WTA retains exactly five bins per module. The max
does not represent span order. Two spans with identical token multiset have
identical annotation vectors independent of token ordering. The raw prompt
still participates in the external training sequence, so loss of ordered
span information in this *oracle branch* is not proof of total language
failure. Report span cardinality, cleanup correctness/ties, pooled-collision
classes and actual physical traces separately. Source context:
[Soulos et al. ACL BlackboxNLP 2020](https://aclanthology.org/2020.blackboxnlp-1.23/).

## 3. Exact feature equivalence ceiling for native captures

For actual eventful POST-ROLE and POST-AXIS decoder inputs x and independently
unambiguous next-token IDs y, group positions by exact numerical feature
identity G. A deterministic feature-only classifier must assign the same
winner to every row in G. The empirical maximum top1 is therefore bounded by

`Σ_G max_y n_(G,y) / N`.

Every probability predictor from that exact feature vector shares one
conditional output distribution across G. Minimizing CE yields empirical
frequencies p_y=n_(G,y)/|G|, hence a universal empirical lower bound

`NLL ≥ Σ_G |G| H(p_G) / N`.

These bounds are necessary, not sufficient, for a constrained native dot
product projector. Distinct feature vectors may still not be separable.
This diagnostic complements the existing pairwise column-cap margin
certificate and norm/vocabulary NLL bound. Exclude eventless observations
and report their denominator separately, refuse ambiguous next-token
alternatives, and retain separate EOS/content counts. Exact identity is
not clustering at tolerance; for near but distinct features use the
existing norm-constrained pairwise/multi-constraint diagnostics.
This diagnostic does not intervene in decoding, fit a projector, or
make a claim about stateful generation recovery.

### Reproduce

```bash
PYTHONPATH=$PWD python tools/probes/vsa_collision_audit.py \
  --vocab /path/to/pinned/vocab.json --merges /path/to/pinned/merges.txt \
  --seed 19 --scope both
PYTHONPATH=$PWD pytest -q tests/test_w31_vsa_collision_audit.py
```

All described measurements are CPU source fixtures or public reference,
not the recipient checkpoint. No weights or native source changes.
