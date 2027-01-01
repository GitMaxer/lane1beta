# A15 · Actual sensor path in 16 temporal rotor blocks (64D)

Split observed gyro path into 16 ordered contiguous segments. Sign/no
bias policy from A14, reapplied to same 174 source events (post-hoc
compression, no new population). Each segment stores signed rotor,
counts separate. Endpoint product equivalent to full ordered path:
mean max|Δv| 8.64e-16; Euler same 9.42e-16. Endpoint measured gravity
error .08090, reverse segment order .50914. Commuting **inside each short
segment** then ordered between segments .08065, effectively same, so
fine-grained chronology is not needed for this endpoint metric.
Distinct raw paths can share segment rotors; source topology/witness
remain separate. 33,751 source samples, estimated average raw FP32
2327.66B vs 64D rotor payload256 B + 32B counts (8.08x endpoint
representation, not raw lossless compression). Numerical local splice
reverses one segment and compares full rebuild, not an observed alternate
physical outcome: 174×60=10,440 unchanged coordinates exactly.
2/2 tests, including empty slots and exact local revision.
