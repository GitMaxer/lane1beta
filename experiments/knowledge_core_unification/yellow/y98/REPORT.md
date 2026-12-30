# Y98: exact endpoint reduction of all-rival interpolation debt

In Y97's fixed local segment v(t)=(1-t)z+t x, each individual
rival margin violation line is affine in t. If that line is
strictly negative at both endpoints (conservative numerical
padding), it cannot contribute to positive floor debt anywhere
on [0,1]. Compile the remaining lines once, exclude own target,
then evaluate the exact max hinge per protected source row.
No top-k truncation, approximate retrieval, or live writes.

Same exact reconstructed native phase3 W and 36 current actual
read probes (18 historical native ONSET update candidates,
369 positive other-source trials; 50,257 vocab entries).
18,544,464 rival lines scanned once per candidate set, only
71 lines retained over all candidates (99.999617% discarded).
162 grid debt comparisons, max absolute error 3.33e-15.
72 selected direction checks at 0/.25/.5/1 budgets, all exactly
identical FP64 direction coordinates to dense Y97. Dense solve
2.434s vs endpoint solve including compile 0.398s (6.11x),
one concurrent CPU environment timing, not whole-model speed.
Two tests covering randomized 24 fixtures (dense parity) and
target exclusion. Original Y97 native FP32 clone proof remains
the source for actual rounded margin outcomes. No runtime
substitution or default activation. A future endpoint-certified
native debt control must still test all live acquisition,
physiology, and source ownership criteria.
