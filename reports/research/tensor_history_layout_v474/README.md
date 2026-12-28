# V474 Tensor layout and alias guards

Focused tests: exact non-overlapping transposed versus dense stride, distinct equal-value local tensors and repeated object alias; reject nonzero offset, overlapping layout and lazy flags. No new native source clocks in this phase; subsequent V475/V476 requalify final format.

Machine-readable [focused tests](tests.txt). Research-only, no execution permission or default/native main change.
