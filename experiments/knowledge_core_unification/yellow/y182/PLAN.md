# Y182 lossless V2 metadata deduplication
V1 typed bound source snapshot includes two SHA digests per
record that are deterministic derived functions of stored
metadata/payload/original SHA (packed payload digest and
record seal). Whole trusted snapshot SHA already checked
before reconstruction, exact expected live Binding inventory
still mandatory. V2 stores only essential source/fact/original
SHA values (three) and reconstructs both redundant digests
canonically on restore. Save 64 bytes per row independent of
codec; do NOT remove external trusted snapshot digest or
current scope/expected source checks. V1 backward-read and
default unchanged, V2 explicitly selected. Validate corruption,
malformed V2, V1 and V2 exact immutable records, full actual72
read/score hash parity and file byte/latency comparison.
No native authority grant, default/main/shared unchanged.
