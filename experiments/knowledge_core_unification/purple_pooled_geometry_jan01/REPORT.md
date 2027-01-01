# W30 — bounded shared geometry pool (detached, NO-GO)
We reuse the W29 policy frozen at `648ffae7a0e518c957d58215e99593b6d0ac77e9c0c03f3e97eecb4e009601b9` without held retuning. The new reader uses authenticated page metadata to estimate shape without materializing Walsh signs; dynamic row/factor partition, bounded demand metadata, and exact reachable auxiliary heap audits operate within a 448 KiB logical auxiliary cap, 96 KiB pair partition, and 32 MiB modeled call work. The modeled work includes geometry, selected source proof scratch, request/directory/output metadata; this is not a physical process RAM guarantee. No runtime/default activation and no source-authority duplication.

## Independent held actual persistent source experiments
Three disjoint worlds: 25611 repeated 48 addresses/256D; 25613 correlated 96/256D; 25617 unstructured 128/512D. Each arm saw all 855 calls / 2235 requests, 2223 positive and 12 negative; all matched source-qualified full read (including exact per-field proof, no hidden slot/source omission); 24 actual CAS and 36 append transactions across the three worlds per arm. Full read comparisons run before measured controlled reads. Revision, weak witness, qualification, conflict, resolution, revoke, reacquire, ABA. All three raw result JSON are inspectable.

| Arm | Total measured read ms | Aux heap peak per world B |
|---|---:|---|
| Strong normal stock flat | 9253 | 0 / 0 / 0 |
| Shared packed flat | 16346 | 0 / 0 / 0 |
| Original normal full integer | 24844 | 206177 / 530085 / 503775 |
| Prior W29 fixed adaptive | 26642 | 175848 / 292345 / 233625 |
| Exact-heap audited full | 36045 | 207332 / 455197 / 388966 |
| Pooled budgeted adaptive | 36506 | 218076 / 452463 / 427831 |

Pooled audited peak (including structural mutations) 218076/458429/457237 B; pretrim 218076/525697/457237 B. Correlated structural mutation transient excess 66945 B is explicitly counted before trim, not persistent admitted heap. Maximum modeled call work 19156909 B, maximum modeled work plus resident 19615661 B. Whole shared-process RSS high-water 57616/73744/81980 KiB (all interleaved arms); it is not specific-arm allocation. Long-lived repeated geometry improves selected decoding but audit overhead dominates overall read; no end-to-end benefit over original full or flat. The exact audited full control is also slower than normal full, which remains the strongest fair speed baseline.

## Capability boundary and tests
12/12 focused tests passed. A raw ordinary external `issued.read_batch` bypass can increase actual shared auxiliary heap to 478792 B without entering this accountant, before explicit next audit; thus this detached controlled wrapper **does not** claim a hard cap under arbitrary external raw reader use. Only audited calls can certify retained auxiliary cap; external use must be explicitly followed by audit before issuance. This exposed boundary and structural pretrim excess are blockers for unconditional promotion. Next experiment: charge immutable LRU entries and bookkeeping incrementally, enforce a controlled geometry capability, and independently audit true reachable heap. The normal stock/flat paths remain mandatory controls.
