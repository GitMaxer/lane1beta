# CAM owner-scoped evaluation and bounded observation hardening

Research-only repair for #21, originally implemented against `1a4952de84cf121e4e890222dce7407796375cb9` (Phase XI), frozen as `2814612509a2edbc675ea7ef0e3609a78a75062d`, then cleanly ported without overlapping code changes to current Phase XII base `1a60307dcbd493e4f24a4381090fb1d175f5530e` as code candidate `0a9636998ba767ea461902030856b978a34cf509`. No main promotion or new language mechanism. Original scoped policies and learned candidate remain experimental.

## Revocable authority

Previously a copied ContextVar retained the active CAM policy after its originating scope exited. An unrelated later read-only evaluation of the same owner could unexpectedly run a shortened CA3 read. Resetting the ContextVar token affected the original context only.

- The genuine Flat evaluation context manager now reserves an external owner transaction before snapshotting, enters only when native read-only has actually started, and revokes before rollback. The registry tracks owner identity, native depth, transaction ancestry and actual thread/asyncio task. It is not a serialized owner field or a second model state. Concurrent same-owner evaluation is rejected before snapshot; a manual depth flag is not an admission.
- CAM cue/CA3 and context-transport leases are independently revocable shared references, not authority in a ContextVar alone. An enclosing transaction immediately bounds nested scopes. A top-level trial intentionally spans sequential evaluations in its original execution context. A context copied from an earlier retired evaluation cannot re-enter an active trial; copied scopes whose lease has ended are inert, and may explicitly open a new trial when properly authorized.
- Every exception revokes the scope; stale copies do not pin the receiver, asyncio task, or accumulated trace tensors. A live lease cannot be accessed from another thread/task or an unrelated context on the same thread. Ordinary foreign-owner calls are inert. Direct unsafe owner mutation outside the native evaluation API is not a security sandbox.
- Context capture resets query ownership when moving to the next independent actual transaction; incomplete capture cannot cross it. Separate training scopes (yoked/fork/transport/axis-credit) meet different lifecycle requirements and are not admitted to production by this repair.

## Bounded capture

`context_transport_trial(core, policy, limits=CaptureLimits(...))` retains actual complete evidence or raises, never invents or drops events to achieve a budget. Default retained tensor ceiling 64 MiB/16,777,216 cells, temporary explicit tensor payload bound 32 MiB, total CA3 calls 4096 and per-query 128, queries 256, rows 4096, frames/row 512 and metadata items 1,000,000. These defaults may reject a long full-size observer before admission; caller-configured bounds remain capped. Explicit tensor payload accounting is not native owner memory or backend peak RSS.

Both total and per-query CA3 counts now charge before actual native readout computation. Before frame conversion/copy/stack/mask, inspect actual frame geometry and reserve all retained output cells/bytes. Build one CPU result tensor per field, without materializing full frame stacks on the native GPU; preserve raw physical values and final-source masks. Independent CPU copies include genuine full registered-vocabulary logits, all frame source activity and decoder coordinates. Exact retained payload counters, measured in the tiny fixture, are exposed on scope exit as `capture_usage`.

## Verification and admission

New tests use the actual native CA3 and `run_native_generation_probe` entry points, not synthetic depth changes. They cover normal/nested/sequential transactions, stale copied contexts, foreign thread/async task, empty context, manual spoof, enclosing transaction expiry, exceptional exact state restoration, disjoint consecutive query receipts, native frame-value parity, exact retained tensor count, pre-allocation rejection and CA3 pre-computation refusal. All 17 new tests passed; the immediately related focused suite was 36 passed/1 deselected on one-thread CPU. Completed verification on exact frozen code:

| Gate | Exact tested source | Result |
|---|---|---|
| Extended native Phase VII fork/same-pretarget swap, ordered preparation control, native free-generation rollback, lease/capture and policy/stepwise tests | Phase XI repair `2814612` | 57/57 passed, 54.30 s |
| Focused native lease/capture, cue/CA3, matched stepwise, ordered control and Phase XII pair-balance contracts | Rebased Phase XII repair `0a96369` | 47/47 passed, 1 intentionally deselected (extended Phase VII already tested on frozen Phase XI), 11.05 s |
| Default inference, seeds 17/29/53, exact Phase XII base versus repair | `1a60307` versus `0a96369` | 27/33 raw receipts exact; 33/33 under the pre-existing explicitly declared projection of generation wall latency and process-local pointer fields only |
| Default training, seeds 17/31/53, exact Phase XII base versus repair | `1a60307` versus `0a96369` | 21/27 cross-process report fields exact (initial state, cortex, SLL, RNG, clock, spiking metrics and free receipt); 6 full posttraining/restore runtime-hash fields differ across processes, as in the earlier documented limitation, not normalized away. Each of six individual runs restored its own complete raw posttraining hash exactly. |

All comparisons are tiny native CPU controls on separate exact checkouts, not assertions about trained master or G3 behavior. A transient first extended attempt aborted under its source identity guard because an additional local edit occurred while it was executing. The complete 57/57 run above was repeated on a clean frozen commit. Full research CI and CUDA remain unexecuted here. The exact Phase XII base and repaired inference/training JSON receipts have SHA-256 respectively:

- Inference base: `25ee3c237487cc89333d18310a34d33f17f20ab88552313b34f22642e5ef19c1`; repaired: `3fbe9a3d5be07acd96d04c5a29335e7f691f35bf35f51bd470dbb654a0cafeaa`.
- Training base: `39de8e1ed550dada624f15a491485763baa4f367913df853e1a87493db8ca309`; repaired: `251b75db45f887d6e4500f8ac902532532d6da507e62711fd38c4077d20e7b02`.
- Frozen extended and rebased focused test logs: `dd3b146ebf6309b06856e04bb7db484ab6b46162004dcec9b313568e3067593a` and `84ee099a4582848c06a49711bb5e6e45ab6c1362c4804109fbcef25f05bc74e8`.

## Independent scientific verdict

Phase XII's [paired midpoint report](CAM_PHASE12_PAIR_BALANCE_2026-12-27.md) remains negative. True midpoint correction reduced the training common-eventful mean absolute offset to 1.61631 versus 1.63581 for the rotated control, but on fresh common-eventful cases the true offset was worse (1.74299 versus 1.68309) and the true weaker margin was also worse (-1.72413 versus -1.66643). Of 48 fresh conditional pairs, 47 were jointly eventful; 0/47 had opposite actual EOS signs or both positive full-registered-vocabulary target margins. Among 48 fresh free pairs, only 6/48 reached both eventful fork opportunities and 0/48 were both exact+learned EOS. The prospective pure midpoint-only reference bound ruled out 35/36 pairs within its declared protected geometry. These are Phase XII's own reported tiny-fixture results, not new behavioral experiments performed by this software repair.

Repaired software scope and bounded observation **do not** establish fresh contextual or EOS competence, continued plasticity, retention, private G3 compatibility, GPU performance, or production eligibility. Do not interpret charged capture tensor payload as backend RSS or a G3 allocation benchmark. Keep the native hooks and training experiments on research pending those gates. No live main promotion or new GPU run is justified by this change.
