# Stage35 — trained native T4 portability: third exact device barrier localized and crossed
Public source 94537640f7abac1e5a044fd134093d5675f21ede, live runtime
c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a.
Actual official **FREE Tesla T4**, Torch2.14.1+cu130, source and tokenizer verified.
Recreated fixed1979 CPU 360 training ticks/70 native updates. Two trained,
two heldout fixed actual full-vocab free cases, original vs all-three patch
CPU exact full-rank, decision and tick parity 4/4. Move acquired owner to CUDA:
W/dense/sparse CA3/clock hashes exact. Prior Stage20/25 actual device failures
were CA3 CPU sparse drive vs CUDA cosine, and CUDA phase-map NumPy conversion.
With those two disposable runtime patches, actual native GPU first read and
separate uninstrumented rerun both fail in:
`ziwago/cortex/next16_core.py:1075`, `route_pole_to_sub_bank`,
`torch.dot(pole, d["pole"])`. Full actual traceback and device inspection:
router `_pole` explicitly normalizes a CPU vector; Flat.to(cuda) moved all
eight stored domain poles to cuda:0. Third minimal transient correction
`torch.dot(pole, d["pole"].to(pole))` applied **only after** exact observed
error, no persistent learned bank state alteration.

After all three corrections, **4/4 actual GPU native completions, 4/4 exact
target+EOS, 4/4 same token decisions and physical clocks as CPU**, every first
and STOP target rank1. All eight CPU/GPU feature hashes differ; measured
margins differ (e.g. first .33618→.36155, heldout .02877→.04007).
This is targeted functional portability, **not bitwise parity or full-panel
GPU quality, speed or scalable geometry proof**. Next full16 native panel and
GPU-acquired training owner, then more representative geometry; evaluate CPU
ownership of router state as engineering alternative before production patch.
No main/living source edits. Actual 8 CPU +4 GPU free observations, 108 eval
ticks, 360 CPU train ticks/70 updates. Exact device-local owner restores.
GPU peak allocated 240.70 MiB at 4×256, guarded process RSS1903.68MiB,
178.52s including CPU acquisition; no performance comparison from mixed time.
Short async RPC polling successfully transferred and SHA-verified full
compressed raw receipts; own disposable runtime deleted, active runtimes0.

Engineering handoff: `candidate-device-boundaries.patch` contains only the
three actually tested source expressions. `git apply --check` succeeded
against this research checkout; patch is NOT applied to living code or main.
The router transient CPU copy is minimal correctness-first evidence, not a
performance recommendation; investigate preserving the whole CPU-owned router
contract in Flat.to before optimizing GPU path. Full panel and GPU-native
training qualification remain pending.
