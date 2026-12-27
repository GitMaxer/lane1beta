# ZANO Wave 17 validation

Observed local execution, not a verified checkout of this branch. Git clone failed DNS resolution. Local copies may differ from repository bytes.

- unittest discovery: 46 passed, 0 failures, 0.014 s.
- Graph chemistry 6, adaptive dynamics 7, metabolic wiring 8, living connectome 8, temporal connectome 8, sparse mesh 4, event scheduler 5.
- CSR beta warning observed.
- audit_long.py: peak 5.029670986367307e-07, final 2.597154650230138e-07.
- audit_tensor.py, single-thread CPU, FP64:

| N | scalar ms | tensor ms | ratio | max error |
|---|---:|---:|---:|---:|
|32|0.6082|0.0380|15.99|1.1102230246251565e-16|
|128|8.2020|0.0569|144.08|1.1102230246251565e-16|
|256|30.8230|0.1083|284.70|1.1102230246251565e-16|

These are primitive benchmarks, not native Flat speedups. No CUDA, full suite, unified tensor engine, or learning-quality validation in this run. Prior pass claims without execution logs should not be treated as evidence. Next gate: exact branch checkout, complete unittest discovery, unified engine ablations and scalar parity.
