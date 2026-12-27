# Explicit compact LocalProjector checkpoint candidate

Base `a1666d01d7dfccb0d9ec6ebb15177b300e8a4844`; inspired by PR #19 `d294eca`, with stricter admission than the original proposal. This is an opt-in accumulator storage codec, not activation of sparse readout/training or any change to the live decoder. Existing `state_dict`, `resume`, `observe`, `commit`, default checkpoint formats and physiology are unmodified. Source hash changes; strict trainer anchors and factorized source qualifications must be independently requalified before an integration decision. Do not silently re-pin.

## Exactness boundary

- Compact schema has exact keys and canonical CPU tensors: double Gram and supported cross statistics, int64 support/counts, sorted unique in-range integer column addresses. No fractional/coercible addresses, duplicate/noncanonical records, nonfinite values, nonpositive supported counts, malformed geometry or unknown keys. Exact integer vocabulary and unchanged prefix extension. `pending=False` rejects incomplete historical support as dense resume does; `pending=True` may retain zero-support columns.
- Export explicitly rejects protected retention/conditional state, negative counts, nonsymmetric/nonfinite Gram, cross overflow and unsupported residual/noncanonical signed-zero bytes. Supported negative zero and Gram signed zero are retained exactly. The omitted cross columns are bytewise +0; all rejected input is untouched. No stateful cache, mutation of the target readout, or replay. Canonical support stores exact bytes, independent of the owner; the restored owner is independent of receipt storage.
- Export scans cross blocks of at most 1024 columns, not an entire dense inactive subset. Restore validates all receipt structure and statistics before creating the final dense accumulator, with no second full-vocabulary reconstruction copy. No promise of a sparse *in-memory* training owner or a particular peak process RSS. Quiescent single-writer statistics only; accelerator operation not tested.

## Bounded CPU evidence

One-thread CPU test gate: 49 passed tests including original local/scalable/conditional projector regressions and explicit compact codec tests. Native 3×128 fixture seed29: two actual public first-prefill eventful captures; full dense versus compact restored state bytes, committed weights, actual free native response (wall clock latency excluded), raw in-evaluation owner state and raw post-evaluation owner rollback all identical. No synthetic feature substituted for either native observation. This is a parity test, **not** evidence of improved language learning or G3-scale/GPU readiness.

Single bounded storage measurement, width 516, vocabulary 4096, 32 observed columns, 128 rows, seed29, exact equal restored state:

| Receipt | torch.save bytes | export ms | save ms | restore ms |
|---|---:|---:|---:|---:|
| Dense | 19,085,153 | 28.98 | 59.29 | 78.11 |
| Compact | 2,277,021 | 15.35 | 1.78 | 3.00 |

8.38× serialized size reduction; single sample timing is descriptive, not a promotion claim. Shared-process observed peak RSS 338604 KiB, not independent arm peaks. Gram remains dense; token vocabulary metadata and support occupancy bound achievable compression.
