# Y147 reusable experimental packed correction bank
Y146 measured 75.92–76.95% payload reduction with selected source-only
mixed codecs, all72 represented candidate winners certified. Implement
bounded immutable per-source compressed delta storage: exact signed
packing, integrity and shape checks, owner identity and exact projector
revision/row/fact binding, no fallback on mismatched scope. This cache
does NOT grant native source authority; caller must independently verify
actual current fact permission, row and source occurrence. Keep no
dense original FP32 correction except explicitly chosen FP32 codec.
Use one common immutable owner/projector revision and independent
source binding. Return decoded correction and conservative error
bound only to exact matching scope. No token selection or score
replacement. Source metadata includes error bound, typed scale and
codec; integrity includes payload and binding. Exact actual archived
Y145/146 two-owner correction vectors reproduce independently selected
codecs, 72 decoded values and payload sizes; compare SHA and error bound.
Test missing/stale/foreign owner, revision, scope and corruption,
cap, degenerate/zero and deterministic encoded bytes. Measured payload
does not include Python object/storage provenance overhead. Experimental
isolated module only, not authorized active native integration.
