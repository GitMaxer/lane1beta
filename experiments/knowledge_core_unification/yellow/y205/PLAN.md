# Y205 exact block-elided payload codec for grouped source drift
Grouped and transition-grid source vector often has exact zero native
blocks. Preserve the existing chosen int4/int8/fp16/fp32 codec and scale,
error bound, full original packed digest and decoded bytes. Encode four
disjoint native blocks as raw, canonical zero, or signed-zero bitmask
(float codecs only). Two bits/block, deterministic reconstruction of the
original packed payload; reject malformed lengths/flags/digest and
reserved code. Use only if payload saving exceeds one mask byte; whole-row
zero/signed-zero record stays original. No new quantization error or
winner proof required beyond original exact packed-byte reconstruction.
Test all modes, signed zero, malformed/tampered and exact actual Y204
candidate vectors from both archived source cohorts, group LP and
transition grid. Measure payload and isolated reconstruction/decode
component, not native live memory or runtime. No snapshot format/default
changes; candidate only until native group correction qualified.
