# P20 — do not consolidate additional teacher-forced STOP trajectories
Two actual common A72 native seed2963 arms, context/fact. 2,216
physical ticks, 271 native SLL updates, 80 real free calls, 6 focused
component tests PASS. Exact same native source/teacher and physical
score/weight receipts in waves 1–2 against independently executed P19
hard references; divergence in wave 3 only, after added anchors
become active. Exact common branch pin bce7df6f.
 
Both arms admitted 12 new trajectory directions in wave2: **all
12 were STOP**, no additional lexical anchors. Original 14 primary
anchors preserved. Actual rank rose 14→26, maximum measured
protected unit-read logit drift <4.77e-6.
 
| Final native held exact+learned EOS, seed2963 | P19 hard | Dual trajectories |
|---|---:|---:|
| Trace withheld context | 7/16 | 1/16 |
| Fact trace authorized | 3/16 | 0/16 |
 
Actual first reads remain eventful. Old train-read orthogonality
itself is successful, but growing the protected set reinforces
immature closure and harms physical semantic expression. This is
a real negative integration candidate, not an optimization to
activate. Multiple read trajectories have a useful role only
after actual episode qualification, not indiscriminate local
teacher-forced STOP rank1. P23 tests a joint content+EOS admission
gate. No main/default/GPU.
