# Wave36 — FP32 physical credit and bounded controller admission

Base `f0ff9fe`. No GPU/G3/checkpoint weights, no default physiological equation redesign.

## Defects reproduced and repaired

- **Native mixed precision.** The actual FP32 local synaptic rule accepted reduced-precision event payloads, then used mixed-dtype matrix products that could fail after trace or telemetry writes. An external autocast region also rounded the products before their FP32 tag/eligibility reservoirs; sufficiently large sums overflowed FP16 before the existing divide by batch count. Widen FP16/BF16 inputs before reduction, and isolate the FP32 physical credit rule from ambient CPU/CUDA autocast. The ordinary non-autocast path remains identical. This does not disable AMP in external training, nor claim support for converting an entire living organism's master state to half precision. Reject unrepresentable finite scalar gates and their immediate products before writes (not a general guarantee for arbitrary corrupted tensor payloads).
- **Homeostatic row update admission.** Previously a nonfinite row norm could pass positivity and be durably updated; a row whose target was invalid could still have its weights clipped when another valid row was scaled. Restrict changes to eligible finite-norm rows. An actuator rate or step budget of zero means exactly no durable mutation, even when a finite huge sigma factor would otherwise evaluate as 0×∞ or clamp a previously out-of-bounds contact. Fail before writes if a non-neutral factor computation is nonfinite.
- **Late-zone invalid telemetry.** Controller now reads the same per-zone scalar rate diagnostics before any write, rather than after earlier columns have changed. Invalid local target, rate mean or metabolic gain cannot be accepted into a partially mutated multi-zone control transaction. No additional rate reduction on the ordinary path.
- **Idle elapsed clock.** A finite interval and positive finite tick size can have a nonfinite quotient. Reject before changing neuron state; do not throw on the final integer tick-count conversion after passive relaxation.
- **NMDA intermediate range.** Reduced-precision exponential overflow can incorrectly produce zero even when multiplication by a low Mg coefficient would yield a normal gate. Exceptional coefficient conversion can yield ∞×0 for finite positive voltage. Compute log odds in widened precision for reduced-precision or exceptional-coefficient cases; ordinary FP32 expression unchanged. This is the existing idealized Mg-block equation, not a new receptor model.

## Primary sources and new measured diagnostic

- Micikevicius et al., ICLR 2018 [Mixed Precision Training](https://openreview.net/pdf?id=r1gs9JgRZ): master FP32 accumulators are important for retaining small updates in low-precision computation. Lane1's external trainer may exploit AMP; a persistent local eligibility rule must make its intended accumulation precision explicit.
- [PyTorch AMP documentation](https://docs.pytorch.org/docs/2.16/amp.html): reduced precision outputs from an autocast region should be explicitly widened before a sensitive FP32 subregion; otherwise dtype mismatches and precision loss can occur. The Wave36 change implements that contract locally.
- Turrigiano et al., Nature 1998 [Activity-dependent scaling of quantal amplitude in neocortical neurons](https://doi.org/10.1038/35996): homeostatic scaling was observed as a broader proportional response to activity, unlike contact-specific Hebbian plasticity. This supports distinguishing scaling eligibility from undocumented clipping/repair. Existing bounds and row-proportional objective are unchanged.
- For the Mg-block domain, [Jahr and Stevens 1990](https://doi.org/10.1523/JNEUROSCI.10-09-03178.1990) is retained as a physical model reference, not evidence that these numerical extreme inputs occur biologically.

### Controlled CPU mixed precision experiment

Independent baseline/candidate process experiment, seed 76 for data, seed 22 for synapse, Npre=64/Npost=32/density=.75, B=8, 64 clock/teaching steps, dt=32 ms, nonzero signed errors and phasic DA alternating −.3/+ .3, f_mod=.4. Clock and data unchanged. Compare each ambient autocast treatment with ordinary FP32 reference of the *same* source. Max absolute tensor-coordinate differences after 64 steps:

| Source / ambient autocast | eligibility | tag | fast weights | slow weights | SI omega |
|---|---:|---:|---:|---:|---:|
| pristine f0ff9fe / FP16 | 2.015829e-4 | 0 | 1.622411e-7 | 1.937151e-7 | 3.248533e-8 |
| pristine f0ff9fe / BF16 | 1.883790e-3 | 0 | 3.124369e-7 | 2.384186e-7 | 1.386306e-7 |
| revised / FP16 | 0 | 0 | 0 | 0 | 0 |
| revised / BF16 | 0 | 0 | 0 | 0 | 0 |

An additional direct fixture uses a B=1024, Npre=Npost=1 contact, prior presynaptic trace=200, current input=1. The native trace mix is 80.6; a raw batch sum near 82,534 exceeds FP16 max=65,504 even though its average is only 80.6. On the baseline ambient CPU FP16 path eligibility becomes nonfinite; revised eligibility and full state equal explicit FP32 execution. This is a deliberately bounded numerical witness, not a claim that G3 has that event distribution.

### Proposed external trainer/physical integration check

Establish separate precision identity in each slot/manifest: forward and reduced input representation, live master accumulator dtype, reduction dtype, rounding scheme, and exact corpus/seed. For each same-organism native response fixture report the distribution of update magnitude against FP32 ULP at the existing weight, accumulation drift over repeated matched prefixes, signed effect on measured events, and exact state restoration. FP16/BF16 throughput comparisons alone are insufficient to establish live learning fidelity. No blanket prohibition on mixed precision outside the physical credit owner.

## Verification

- 190 targeted CPU tests passed; all 18 new regression cases failed on pristine baseline and passed candidate (zero-step-budget fixture explicitly includes an out-of-bounds contact to detect undocumented clipping).
- Ordinary FP32 native state exact SHA in independent pristine and candidate processes: B2/N32 CorticalColumn (10 mixed learning/frozen calls, 4 SOC controller calls, 5 ms idle) `fc0f873d14cb8cd71eaf4ac60ed76136849163b36c4e2bc3f9c8827ee7ca0adc`; six HetSyn clock/learning calls `db1a84986abd423bc827419c00d29ebe8d2c5c4d8e31c4ee0cce09dc5d78fa23`; controller `3717f91269e0295c2320fd67006dbcf21d3e253e53b08d8e5e96e5ede8fe66c7`. All three match.
- No GPU, end-to-end speed, held-out language quality, or native G3 confirmation. The FP16 and BF16 autocast numeric witnesses were run on CPU.
