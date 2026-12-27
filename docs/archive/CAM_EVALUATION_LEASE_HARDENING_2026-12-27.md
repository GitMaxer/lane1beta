# CAM owner-scoped evaluation and bounded observation hardening

Research-only repair for #21 on source `1a4952de84cf121e4e890222dce7407796375cb9` (Phase XI). No main promotion or new language mechanism. Original scoped policies and learned candidate remain experimental.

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

New tests use the actual native CA3 and `run_native_generation_probe` entry points, not synthetic depth changes. They cover normal/nested/sequential transactions, stale copied contexts, foreign thread/async task, empty context, manual spoof, enclosing transaction expiry, exceptional exact state restoration, disjoint consecutive query receipts, native frame-value parity, exact retained tensor count, pre-allocation rejection and CA3 pre-computation refusal. All 17 new tests passed; the immediately related focused suite was 36 passed/1 deselected on one-thread CPU. Extended tests and default parity must be run on frozen candidate source separately, and the full research CI still applies.

The prior Phase X and XI behavioral results remain independent: repaired software scope and bounded observation do **not** establish fresh contextual or EOS competence, continued plasticity, retention, private G3 compatibility, GPU performance, or production eligibility. Do not interpret the bound as a G3 allocation benchmark. Keep the native hooks and training experiments on research pending those gates.
