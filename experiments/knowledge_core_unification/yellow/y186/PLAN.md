# Y186 scaled packed-only bank and wire snapshot stress
Use actual 72 qualified Y143 correction vectors and exact Y161
codec choices only as value distribution, repeat under clearly
synthetic distinct row/source/digest identities to test storage
implementation at 256/2048/16384 rows. This is not a native
knowledge/recall scale proof. Full FP32 equivalent Record vs
packed-only signed-zero/codec bank, canonical V2 file bytes,
retained Python allocator and build/restore/lookup component
costs. Verify exact synthetic sampled record decode and scope.
At max32768 entries test packed capacity; original full FP32
payload exceeding 64 MiB expected reject. Bounded memory; no
large persistent generated file or default/native/main/shared.
