# HDC46 — exact reuse of actual token bins for native SLL initial projection

Two fresh actual public BPE encoders seed9271/9273; all 100,514 initial 516D columns (each dense matrix 103,730,448 bytes) **bit-exact** to actual `token_code_to_projector_column(encode_token_id)` reference, and entire final native-style column-normalized matrices exact. Source mutation refused. Optional batched normalization also bit-exact for all 100,514 columns with max diff0 under these CPU source/shape conditions; not generalized to other devices/widths.

| Seed | Native standalone column build | Shared compact TDR compile | Fold from existing bins | Batched fold |
|---|---:|---:|---:|---:|
|9271|78.52s|52.09s|4.096s|1.724s|
|9273|41.78s|28.22s|2.659s|1.998s|

When TDR compact index already needed, additional column build is ~19.2×/15.7× faster in these actual tests, including source checks. Building it solely for projector has smaller total gain; HDC49 measures combined same-encoder actual SLL receiver. No compression of learned projector itself, no learned W edited, no actual speech or physiology changed. Only prospective exact initialization of new unlearned tokens with current source owner and native vocabulary lifecycle; review required.
