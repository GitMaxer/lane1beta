# CAM LIX: rank-bounded native CA3 orthogonal residual and projection writers
**Experimental default-off. Strong direct-code improvement versus native Hebb, but no superiority to same-read raw input; high-load decay degeneracy exposed.**

Use only the actual native bipolar CA3 source xi observed during the physical isolated hippocampus `step(learn=True)`, after the original capacity decay. Incrementally form a double-precision basis Q of at most 64 columns with twice-reorthogonalized modified Gram-Schmidt. A new basis vector q is admitted only if its residual norm exceeds 1e-8 of the source norm and rank budget permits it. Compare ordinary native Hebb, native Storkey control, decayed incremental residual (add off-diagonal q q^T to decayed W), and projection target (propose W'=offdiag(Q Q^T), with actual native float32 add/clamp; this deliberately cancels normal decay). Actual source codes, unrelated CA3 sequence and associative matrices, source clocks and read schedules match exactly. Basis storage at rank64: 65,536 extra bytes per fixture, equal to native 128×128 FP32 auto W. QR/projection is a global-in-CA3 mathematical operation rather than a local synaptic rule, and it does not claim biological equivalence.

## Native results

Fresh seeds347/349/353, loads16/32/64/96, native CA3 width128 and capacity17. 2,496 actual physical source writes and 8,640 actual read ticks across matched arms. Direct code completion calls native recurrence without advancing physical clock (1,872 known direct comparisons per arm), then real noisy pre-grid EC queries advance native isolated hippocampus (1,872 known and288 unknown per arm). The nearest raw input is evaluated as a strong same-read control.

| Load | Direct raw | Native direct | Storkey direct | Decayed residual direct | Projection direct |
|---|---:|---:|---:|---:|---:|
|16 (/144)|144|17|134|144|144|
|32 (/288)|288|11|82|150|287|
|64 (/576)|573|11|100|238|573|
|96 (/864)|854|12|84|854|692|
|Total (/1872)|1859|51|400|1386|1696|

| Load | Same-read raw live | Native live | Storkey live | Decayed residual live | Projection live |
|---|---:|---:|---:|---:|---:|
|16|61|9|54|61|61|
|32|103|9|27|42|100|
|64|199|9|21|26|186|
|96|291|9|29|283|242|
|Total|654|36|131|412|589|

Projection direct correct 1696/1872 vs native 51 and Storkey400, but raw direct 1859. Direct bit correction relative to identical corrupted native input at loads16/32/64/96 for projection: +2128,+3967,+954,−4468 bits. All real live arms including projection have lower bit accuracy than their own same-read raw control. Unknown high-bit agreement ≥.9 for projection 0/288 (nearest ID always ranked, this is **not** abstention certification).

**Crucial negative result:** load96 decayed residual has 854/864 direct correct, but **zero actual direct cues changed** and direct raw scores are exactly identical: basis saturated (64 accepted per seed) and original native capacity17 decay drives W RMS to .00324–.00344, while projection W RMS .04393–.04395. This is raw cue preservation, not evidence of high storage capacity. The projection cancels decay and corrects some direct bits at lower loads, but fails high load and live raw control. Do not enable either automatically. Future work: adaptive explicit recurrence gate/strength, actual redundancy diagnostics versus same-read raw, not a claim that mathematically orthogonal memory solves native EC→DG code noise.

Independent audit reconstructs each actual W, exact source hashes, basis, rounded updates, all known/unknown direct/live score and actual clock receipts. Source SHA b06c993f4558f1733462e955b023b6169488e1eb5e5c63b9751c858380351798; [raw gzip JSON](cam_phase59_native_ca3_subspace_2026-12-28.json.gz) SHA d20de1d44733fe0a648215663da63049c0a3c1c463a333c4da8dfd9cf7f98f96; [independent audit](cam_phase59_native_ca3_subspace_audit_2026-12-28.json) SHA 2732663a768fd2b8fd12247fc7a4cba374dfb8158eed7bc2a8704f51c5ff81cd. Unit2 passed.

## Research
- [Personnaz, Guyon, Dreyfus projection rule, Phys. Rev. A 1986](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.34.4217), [Kanter and Sompolinsky associative recall, 1987](https://pubmed.ncbi.nlm.nih.gov/9897963/), [Storkey local incremental learning](https://www.research.ed.ac.uk/en/publications/increasing-the-capacity-of-a-hopfield-network-without-sacrificing/).
- [Developmental sparse structured CA3 connectivity, Nature Communications 2026](https://www.nature.com/articles/s41467-026-71914-x); [geometric capacity phase transitions, ICML 2026](https://proceedings.mlr.press/v306/petrova26b.html).
- [Redundancy maximization in Hopfield networks, Nature Communications 2026](https://www.nature.com/articles/s41467-026-78777-2), [authors' BSD-3-Clause PyTorch code](https://github.com/Priesemann-Group/Infomorphic_Networks). Their batch PID gradient system is not the native one-event rule used here; informs later real redundancy diagnostics and a distinct bounded local information objective.

G3_tested=false; release_permitted=false.

Local CPU contract: 3377 passed, 8 skipped, 15 subtests passed; NightLab 1007 passed.
