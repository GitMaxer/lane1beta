# Wave15 fresh scoped OrientationBank → semantic role blocks

This is a new detached experiment, NOT a replacement for the failed mixed
global orientation model in ROLE_JOINT.md. Fresh seeds 8323/8339 with
actual 2×128 Flat CPU owners and original BPE/VSA assets. Exact scoped
orientation bank v1 source SHA256
fd19f18c50c25f65990164eb1d42264b01a61b3b0bba2d8dc390b15b7b4ac169.
The two contexts (ordinary active/passive and transfer actor/recipient)
have separately learned pair spectra, external absolute sign anchors
and independent calibration. Context label is supplied by the authored
source scope: the bank does not discover or authenticate it.

## Direct bridge

`route_scoped` accepts exact OrientationBank and ContextReceipt,
expected bank digest, selected context model digest, external expected
source SHA and expected context. It rejects stale bank/model pins,
non-observed context origin, foreign source SHA/label, or different
numeric token views/mention spans. It checks the current context model
and anchor pins returned by the bank, candidate-only authority and
declared-source-context-only status, before constructing the same
source-only semantic role schema as the prior joint experiment. It does
not infer or certify a fact. The source receipt and expected text SHA
are exact fixture bindings but do not authenticate the supplied predicate
scope. No target clause, target token, output label or identity enters
source inference.

The scoped callback extension to role_joint_probe.py supplies the source
SHA from actual authored source text, the source context label from the
fixture, and numeric native feature/spans to this bridge. The default
unscoped path was rerun on original seeds 8311/8317; its full result rows
are **byte-identical**, including 8317's inconsistent anchors. No
successful seed reselection or threshold changes.

## Fresh actual results

208 unique producer lexical IDs excluded from 720 distinct operator/held
IDs per seed. Per scope: 16 paired groups (192 paired rows), 4 independent
external sign-anchor groups (8 clauses), and 16 calibration groups.
Exact same held protocol as ROLE_JOINT.md, actual token observations
4,696, actual normal temporal codec events 43,008 per arm per seed.
Native chemistry/cortex clocks remain zero before/after. Both contexts
qualified in both fresh seeds with the declared-source-domain arm.

| Two seeds, declared scope | Correct / wrong / refused |
|---|---:|
| Held source role orientation | 192 / 0 / 0 |
| Swap downstream | 96 / 0 / 0 |
| Semantic role-preserving voice downstream | 48 / 0 / 48 |
| Two-hop composition | 48 / 0 / 48 |

All correct outputs match actual independently encoded gold target
semantic role vectors (tolerance 1e-8). Unknown template for partial M
still refuses. Old by-scope model retained all 88/88 actual source
predictions exactly when the transfer context was inserted into the
immutable bank. 48 explicit unsupported context receipts all refused.
No physical generation or general automatic context typing claim.

**Same-marker qualification remains essential.** Deliberately forcing
incorrect supplied predicate scope on actor-first kept-secret-from /
spoke-to / stood-by forms produces 32 wrong and 16 correct accepted
source orientations across the two seeds. Those stress cases NEVER
enter the downstream M, because the fixture has not qualified their
requested relation. Calibrating both bank contexts with same-marker
unknown-domain observations causes both contexts in both seeds to
refuse entry; all source role/operation requests abstain. This is the
expected limitation of last-context-marker orientation, not a bug
fixable by a digest. The upstream source predicate context classifier
still requires evidence; no autonomous semantic scope discovery is
claimed.

## Reproduce

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m experiments.knowledge_core_unification.hmce.vsa2_residual.scoped_role_joint_benchmark --root . --assets /path/to/asset_root --seeds 8323 8339
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest -v experiments.knowledge_core_unification.hmce.vsa2_residual.test_scoped_role_bridge
```

Pure bridge regression passed (1/1 test with valid source, tampered
numeric view, stale bank/context model, mismatched source SHA/context,
inferred origin and unregistered context). All results pin native,
producer and BPE source hashes. A future bank snapshot version changes
bank digest; validate the new version separately rather than reuse this
v1 runtime evidence. No native physiological learning, Stage 5/6,
factual authority or production activation.
