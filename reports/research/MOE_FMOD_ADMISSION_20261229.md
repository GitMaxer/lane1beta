# Narrow MoE modulation admission defect — experimental candidate

Receiver main 3d230e2ccb419d8a165e19933b7151db8dc1cfb9 has the exact same native
source as c6e3abb. Tested against that native runtime package
87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71.
This candidate is separate from the SLL learning-rate fix.

Before: a float-convertible raw f_mod passed finite preflight but was later
multiplied directly by the gating scalar after actual clock and owner mutation.
On an actual multi-frame scored owner, string, Decimal, float-only and overriding
float subclass each produced TypeError after one tick, both legacy and external
organism-context call paths (8/8); complete MoE state changed. Prior SLL receipt
was still present, RNG unchanged. No general transaction or learning claim.

After: the early real scalar admission rejects these eight cases with
ValueError before the physical clock, complete owner, SLL state, existing
prediction receipt or RNG change. Corrected valid learning retry works. Preserve
ordinary built-in int/float/bool, Fraction, NumPy real scalar and ordinary
one-element real Torch tensor paths, including external authoritative context
override. Do not blanket float-normalize: NumPy narrow precision can round
differently. Explicitly tested nonunit gates and valid types (16 controls),
including actual NumPy/torch dtype and raw multiplier results.

Independent red 8 failed /16 valid controls passed; candidate 47/47 focused
native and historical credit tests passed. Exact adverse eight-case owner
receipt reproduced separately. This does not address otherwise-finite
oversized scalar range policy or SLL step vocabulary transaction. Candidate
changes MoE source digest; current historical Wave42 qualification must refuse
until independently qualified new consumer/source and G3. No main activation.
