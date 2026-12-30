# RFC25-S1: compact state-qualified physical dictionaries
Separate deterministic post-hoc storage diagnostic, not a change to the primary thresholds or native action generation.

The dense signed response dictionary has 8 rays of 1536 coordinates (4 ticks x 3 source zones x 128 neurons). A common exact nonzero row support is recorded only if a 16-bit index per row saves bytes over int16 dense storage. Per-ray int16 scales and measured RMS quantization bounds define a compact state-qualified payload; owner/root/anchor/source/phase/pre-state and uncompressed dictionary pin are mandatory. No unmeasured zero is extrapolated to future observations.

For every bounded signed mixture with nonnegative ray weights alpha summing to at most one, the measured finite-model prediction error of compressed versus original dictionary is bounded by sum(alpha_i * epsilon_i). Therefore the reported compressed-model residual upper bound equals reconstructed residual plus this bound, normalized by nonzero target RMS. A threshold-crossing or null target abstains. Neither the bound nor a successful round trip proves new physical reachability. Native actuation requires independent physical receipts exactly as in the preregistration.

Storage report distinguishes int16 binary coefficient/index/float64 scale+error bytes from actual complete serialized JSON bytes. Both compare against dense float32 coordinates only (without conditioning metadata); actual runtime footprint not measured. Quantized dictionaries are audit artifacts, not inserted into Flat, not used for speech or to carry native semantic authority. S1 does not repair failed native semantic gates.

Audit: `python audit.py --raw rfc25-native.json --out rfc25-audit.json` from experiment directory (or specify full paths). The audit also reconstructs each original source-conditioned input from recorded native q, frozen RNG and action, using exact float32 conversion. Native q provenance remains tied to the actual fixture runner and its artifacts.

Only a primary ledger-admitted source can produce a compact shadow index. Each chosen role must retain its model permit with the bound; if less than two independently qualified owner/source cells remain after compaction, record no compact cells for that source. This does not add native lookup authority and does not change primary experimental results.
