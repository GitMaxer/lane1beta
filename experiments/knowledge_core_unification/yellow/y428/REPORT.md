# Y428 — Exact pinned HKB → logical ZAP → configured structured drive

**Status:** detached read-only join of Y425 planner and current actual Y427 `QualifiedPacket`; this is not physical delivery, native learning, language generation, or a new HKB operator. No writes to knowledge, source owner, or `h`.

## Independent carriers and receipt

64D HMT-compatible ingress `h` remains distinct from the 64×4 HKB field containing three simplex coordinates and one level per facet. The latter is recovered via the real `Memory.recover` and matching `factual` proof through `QualifiedPacket.issue/validate`, not invented from a label. A caller captures `JoinPin` from the exact intended source and keeps it independently. It pins ingress shape/dtype/bytes, source proof, all source pins, exact address (scope/context/time/predicate/roles/identity), owner namespace, epoch, memory generation, width, binding seed, field support, packet payload hash, physical map and topology. **Live owner identity also must match**: independent same-seed HKB worlds have equal generation and qualified packet but distinct live owner identities. The pin retains a strong process-local owner reference; it is not serializable or a native write lease. Do not equate value equality with a live source owner.

Y425 `g` is recalculated from pinned inputs, rather than accepting a potentially stale/forged `Decision`. Expected planner source is the HKB packet source proof, context is `address[1]`, numeric generation is actual HKB epoch, while the separate exact generation SHA is independently validated. Failure of either boundary prevents native-eligible bytes. Each successful or diagnostic exit revalidates the pin/packet, including the original ingress signed-zero bytes. This is a same-process endpoint check, not an atomic concurrent writer lease; revalidate before a physical tick.

## Physical mapping and omitted support

Each of eight explicitly declared logical zones owns eight distinct facets. Each of 64 facets has four disjoint physical cells in a declared two-column, 128-cell layout (256 total). Each logical zone maps to exactly one physical column; all cells are mapped exactly once. No map is inferred from semantics or learned native connectivity. Map and topology structural hashes are independent of their public strings.

For selected planner weights `g_z` and edge weights `g_e`, effective zone gain is

`a_i = g_i + 1/2 * sum(g_e : i in endpoints(e))`.

This is endpoint coactivation gating only: there is no physical edge stimulation or proof of a connection. Endpoint gains sum to 1. For packet field `F_ij`, planned weighted channel is `W_ij = a_zone(i)*F_ij` and output is `D_ij = dose*W_ij/sum(W)`, then explicit physical mapping. Coordinates are never folded into one scalar. Nonfinite, zero or unsupported dose is refused. Every originally positive channel must remain positive: underflow on any channel marks its facet omitted. Partial support is diagnostic only; even providing a smaller `required_mask` cannot make partial factual payload native-eligible. `required_mask` defaults to the complete current HKB support; requesting a facet absent from current packet fails. The output is read-only byte-backed physical-shaped configured drive (2×128), not actual observed conductance or spikes. Normalization preserves configured L1 dose but may discard absolute ungated amplitude; biological dosage is unestablished.

## Executable test

`cd /path/to/y428 && PYTHONPATH=/path/to/lane1beta-yellow /tmp/yellow-native-env/bin/python -m unittest -v` (CPU NumPy 2.3.5, Torch 2.9.1+cpu). Actual `HKB Memory.acquire` on deterministic bound world seed 37501, binding seed 27501. Four observed facets (27,35,50,62). Independent owner seed 37503 for stale/revoked control, same-seed independent clone for exact identity negative.

- Exact ingress FP32/64, flat and 8×8 signed-zero bytes (4 layouts); packet byte identity and actual source validation remain exact. Positive full-support routes use full four-channel physical layout, configured L1=.082; reversed channel mapping preserves expected mapped values exactly.
- Restricted zone route retains facet 27 and omits 35,50,62. Both default complete required support and explicitly reduced required mask yield **no native-eligible drive**; omitted facets are reported, diagnostic output separately byte-backed.
- Wrong owner, wrong generation SHA/epoch, wrong proof/pins/address/packet bytes, wrong map or topology, wrong source/context, ambiguous or generally qualified upstream status, stale/revoked packet and same-generation clone refuse. NaN h/evidence and invalid dose refused. Exact score tie with zero decision thresholds still abstains; low budget and depleted metabolism do not issue drive.

## Next

Native agent can consume `result.drive` only when `status == 'admitted'` and recheck actual pin/owner/source at each tick. For partial result use only `diagnostic_drive` offline. Do not declare physical support solely from a configured array. Required next qualification is matched A/B actual post-CA3 dendritic/spike event traces with stock, pre, post, both, equal-dose sham; physical tick receipts, native event counts, HKB/gen pin, exact owner clock, current physiological evidence, and later full vocabulary/natural EOS. No upstream change or write authority granted here.

Final independent integrated checkout: **7/7** package tests passed, including same-generation live clone refusal.
