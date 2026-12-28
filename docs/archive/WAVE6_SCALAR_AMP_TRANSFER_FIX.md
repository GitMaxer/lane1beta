# Isolated scalar-transfer AMP defect repair

From independently verified opt-in/engineering research commit
`48d0bf4ab9dc45893a3999e70b26b045d2d5e300`; only the narrow defect repair
here, not the broad Phase7 CUDA packing candidates. The existing
`_packed_scalar_readbacks` combines already-reduced scalars into a transfer
container. Ambient CPU BF16 autocast on FP16 scalars could throw
`Unexpected floating ScalarType in at::autocast::prioritize`; each
original serial .item() succeeds. The correction disables AMP only around
this final transport stack on active CPU/CUDA AMP, not around any
physical computation, reduction or learning. Scalar dtype/bits/signed zero,
NaN and integer >2^54 tested. CUDA actual candidate hardware unavailable in
local CPU gate and not claimed. Existing moe source guard unchanged.
