# A25 · Source-current conjunctive relation bank

Opaque fact + source + explicit witness + ordered role IDs. Source
generation and immutable source geometry separate from exact local bank
epoch. Slot correction must retain fact identity; old witness/retired
opaque ID cannot be replayed. Fixed binary superposition tree recomputes
corrected path rather than subtract/add floating-point drift. Source
hash tree per fact, separate from geometry. Current query proof only
issued for unambiguous exact known two roles; numerical vector built
without missing role. One-shot candidate check after full competition
may veto a wrong winner, never mask logits or reveal candidate.
No target retries; no external authentication, digest is not secret.
Source table already knows exact ID, so direct lookup is stronger for
known identity. No claim proposal + proof learns semantic law.
Initial unit tests verify exact canonical tree/full rebuild, stale
proof, contradictory known pair, unknown, foreign bank, old witness,
single-use permit, exact reversion. Later A27/A28 add optional block
and batch geometry paths, A29 shared canonical source.
