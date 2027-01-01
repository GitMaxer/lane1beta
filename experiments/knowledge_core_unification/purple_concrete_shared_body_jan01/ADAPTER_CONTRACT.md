# Explicit concrete adapter contract (experimental)

Use only a caller-authorized real KnowledgeBody owner. Choose geo integer or flat lattice explicitly; no automatic runtime routing.

- ConcreteBody.open(owner, Policy(('sense',), seed, 'geo', True, lattice_bits=40), combined_budget) — FastInteger shared lattice; 'flat' — same dictionary flat control. Fixed cap, no duplicate raw M.
- read(packet), read_packets(tuple[packet]), propose(routes, **policy), propose_batch(tuple[Request]) — compatible public source read/resonance wire, no execution/source authority from proposals.
- write(tuple[Write|Revoke]) — transaction committed to actual source; result distinguishes current numeric M from pending. resume() retries at immutable cap; resume(repack=True) explicitly tries same-source numeric-only repack under bounded working set. No source reconstruction substituted for a failed numeric read.
- export(body) — source journal + exactly one current/retired M wire. Store expected digest in a separately trusted manifest. restore(blob, expected_sha) verifies digest, exact source replay, current/retired M and (if pending) actual suffix CAS.
- Yellow(namespace).receive(body, proposal_frame.wire(), Request(...), expected_state=state_pin(body)); Blue(namespace).receive(body, read_frame.wire(), original_packet, expected_state=state_pin(body)). Independent full-source proof on trusted concrete current state. Receiver receipt is nonauthoritative and idempotent.
- Receiver.checkpoint() serializes bounded replay digests and monotonic source fence; Receiver.restore(blob, trusted_sha, minimum_epoch=trusted_floor) restores it. Keep trusted minimum epoch independently of potentially rolled-back checkpoint. No external authentication/signature claimed.

Current producer/receiver state pin includes exact source journal SHA in addition to namespace, epoch, descriptor root, generation and pending/current status. Prior certificates and old issued object identities are not transported; source-complete audit rebuilt on restore. Exact equivalent checkpoint may replay idempotently; later epoch or same-epoch different journal/root rejects prior/fork receipt. Pending checkpoints with nonjournaled replay-only operations refuse because their original operation proofs cannot be reconstructed exactly.

Benchmark shows exact wire compatibility, actual source closure, and cap/reissue behavior. It does not activate this adapter in native organism, grant speech/motor authority, or prove biological equivalence.
