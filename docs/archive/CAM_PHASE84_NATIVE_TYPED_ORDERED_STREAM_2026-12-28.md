# CAM LXXXIV: exact dtype-attested ordered-word checkpoint delta

## Mechanism
Extend existing lossless neighbor-streaming CAMSTRM1 codec with optional CAMSTRM2 modes 6/7 for 16-/32-bit ordered integer modular residual planes. For each storage word, map unsigned IEEE bit pattern b to ordered bits O(b) = ~b when sign set, otherwise b XOR signbit. Subtract O(base) modulo 2^w, transpose bytes into planes and try zlib; inverse adds modulo 2^w and inverts bit mapping. Exact bijection over all words, including special float patterns, no FP arithmetic in encoder residual/decoder. Only candidates from actual source-attested same width storage and aligned extent; select smallest payload including existing generic modes. Legacy generic path still emits CAMSTRM1, both formats decode with verified trusted byte hashes. Attestation walks *own trusted* CPU data-only checkpoint payload, checks actual storage size/raw content SHA and union of observed tensor dtype aliases against real stored ZIP member bytes; skip ambiguous dtype aliases or nonfloats. Does not accept arbitrary external pickle; actual probe uses weights_only=True. The decoder uses integer NumPy operations not torch tensor deserialization. Types influence compression choice, not correctness of bijection; object is local caller evidence, not cryptographic external attestation.

Research: [ULPack](https://arxiv.org/abs/2610.14184) conditions ordered residual entropy on reference exponent; our candidate uses ordered integer residual byte planes/zlib, not ULPack entropy model. [NeuralZip](https://arxiv.org/abs/2610.09916) reuses entropy code setup, [Brevis](https://arxiv.org/abs/2608.02162) synthesizes reversible tensor operators; both motivate future adaptive candidate selection without implying equivalent performance. [ZipNN low precision](https://arxiv.org/abs/2508.19263) separates float fields; [TorchTitan RFC](https://github.com/pytorch/torchtitan/issues/6178) proposes XOR compressed state transport. [PyTorch 2.16 serialization guidance](https://docs.pytorch.org/docs/2.16/notes/serialization.html) documents offset and metadata-only inspection; [HF Safetensors](https://huggingface.co/docs/safetensors/metadata_parsing) exposes explicit storage metadata, alternative format not used to replace native checkpoint. Native attestation currently loads the own canonical checkpoint payload and hashes values, so no whole RAM reduction claim. Future metadata-only offset verification may reduce setup.

## Actual independent audit
Fresh seeds761,769,773, two true native training exports each (420 actual learning ticks total); both codec arms reconstruct target **byte-identical ZIP** with same SHA and load through ordinary native checkpoint load, exact normalized runtime state, 144 native matched evaluation/physical exercise ticks per arm. Full native trained states (~6.6–6.8 MB) are small fixture, not G3. Sequential timings without heavy CPU gates; all three fixture seeds have generic-first order; this is descriptive and not a rigorous randomized performance study. Actual typed candidates selected149 FP32 storage records total; synthetic example exercises both widths.

| seed | target bytes | generic neighbor delta | typed neighbor delta | typed selected records |
|---|---:|---:|---:|---:|
|761|6,776,959|1,462,923|1,445,550|51|
|769|6,774,883|1,392,686|1,380,622|54|
|773|6,758,163|1,459,930|1,442,406|44|
|total|20,310,005|4,315,539|4,268,578|149|

Typed −1.088% relative to generic, −40.655% versus independent zlib target total7,192,806B (delta requires reference). Median generic encode1.0737s versus typed1.5072s plus .6033s attestation (median typed total2.1105s); decode .0531/.0506s, tiny difference not a speed claim. Storage saving modest in native fixtures; optional better archive size at extra encoding cost. Not default.

Separate synthetic generic float32 + float16 trajectory (target12,584,669B, two 2M-element tensors, small updates): generic4,949,849B vs typed2,533,304B (−48.82%), eight FP32/four FP16 typed records, exact byte reconstruction. Encode3.9785/5.5811s plus .1999s own-source attestation, decode .1297/.1250s; performance and ratio specific to this generated trajectory, not measured on native G3. No CUDA/NVIDIA GPU benchmark. Keep generic default; selective optional typed archival candidate when storage cost matters more than setup/encode cost.

Source pin83ac70177d03b7ded948828ab95e65f2a7518537c13f79415c3cd13ef4d493f0; [raw gzip](cam_phase84_typed_ordered_stream_2026-12-28.json.gz) SHA 14d6137fe127e3bdb567a695d96c84e076cd542e4694298fd0e70dae4282f4f1; [independent audit](cam_phase84_typed_ordered_stream_audit_2026-12-28.json) SHA d312bec328cb329d8cf6bbf2553e82d45a8a474049e5ac3786eafa87bd93fbd1.

G3_tested=false; release_permitted=false.

## Local gates
Focused 6 passed (three new plus three existing stream tests). Full CPU contract selection plus CAM tests: 3,421 passed, 8 skipped, 15 subtests (429.89 s). Separate NightLab/native generation selection: 1,007 passed (99.32 s), not additive.
