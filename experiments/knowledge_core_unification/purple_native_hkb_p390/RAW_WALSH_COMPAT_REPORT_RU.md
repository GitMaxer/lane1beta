# P390 — малая совместимость существующего Walsh-фактора с raw HybridPage: exact, но не новая выгодная оптимизация
Raw geometry sources superposition.py/hybrid_pages.py/compact_hybrid.py/erasure.py/contract.py совпадают байтами между pinned HKB и текущим qualified compact Walsh source (manifest evidence/raw-walsh-consumers.json). Переиспользован **existing** WalshCache/Layout/Factor/triangular solver, affine=False чтобы не ослабить full stock rank/condition requirement. Exact raw float64 signal (включая anchor rows) передаётся непосредственно в existing geometry factor; никакого компактного repack/quantization/ordinal snap, тот же stock _field. Source-origin/current geometry check остаётся RawAddressSession, operator-only bound256KiB, work8MiB, без decoded M. Default raw session stock hook preserved 7/7 checks.
 
Малая compatibility panel — тот же 24-root source fixture, 256/512D, acquire+update. 16 audited page solves, **198/198 exact Field equality** (also tolerant equality), no stock fallback. 120/120 full raw composed receipts exact vs stock raw, 120/120 same-session exact flat semantic controls. Actual factor reuse after source revision where identical ordered address/mask layout: cumulative four cold factor misses then one new-layout miss, 27 hits after update. No signal/source values in operator cache. 
   
Own-process CPU median ms (three rotations, descriptive, concurrent independent tasks):
|D|Phase|raw stock|Walsh cold|Walsh warm|strong raw flat index|
|---:|---|---:|---:|---:|---:|
|256|acquire|68.81|64.72|72.89|38.28|
|256|update|46.34|59.73|40.90|22.00|
|512|acquire|56.45|69.62|45.93|25.39|
|512|update|50.45|67.25|45.71|23.27|
 
Warm speed mixed (0.94–1.23× relative raw stock), cold mostly slower, retained geometry cache209,929–260,928 bytes vs raw signal8–16KiB; strong same-session flat remains faster. This is a true geometry-compatible reuse candidate, **not an efficient default improvement** on small fixture. Keep existing qualified compact adaptive decoder work separate; don't add second long-term operator store by default. No general rank/conditioning or arbitrary fractional field compatibility claim beyond audited pages, fallback required on conservative reject. No physical native ticks. First benchmark attempt completed numerical checks but JSON rejected NumPy scalar accounting; serialization-only fix e21c444, unchanged repeated panel sealed in evidence/raw-walsh-compat.json; no double counting or retuning.
