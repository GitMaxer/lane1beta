# P1ACLS mixed-scalar combined compatibility record

This is a new detached source envelope, not a replacement for any earlier
Wave42 source record. Source stage `155a038f70a5502c0018a3d93ff010454492965e`,
233 native files, aggregate
`ceaafb0f9aa23e2abbda6449a7440957215cd3d869b3c5a718dec931f3b2dc7d`.
The actual source tree is based on `0a8d6dcdc1cdc72f187ac3b916e3bac7499c84ed`
with its README/media/translation blobs preserved.

The only changed runtime files are MoE (opt-in strict clock admission, default
suspended-gap behavior unchanged), BG (reject invalid derived step atomically),
and ACL tiled glia (rare below-epsilon reaction cancellation corrected in the
actual PyTorch arithmetic result dtype, with the old ordinary expression intact).
P1M accounting is a detached tools-only addition. The earlier unactivated ACL
source stage 7865288 exposed mixed 0D/1D dtype behavior; this record qualifies
the corrected source, not that earlier stage.

Actual bounded CPU qualification: 176 focused tests passed, 6 CUDA skips;
all eight direct/consumer commands exited zero. Five audit receipts exactly
match prior P1 excluding reviewed timing leaves, cross-source differs only in
the namespace label. Public default frames/output/restoration exact on 6/6
panels, 48 ticks; full observed exact 2/6 because apical owner cache pointer
identity differs. Four targeted cache receipts have exact semantic fields and
only identity/storage-pointer stamp differences. Native ACL 288 ordinary and
slow receipts unchanged from the prior ACL experiment except source aggregate;
12 mixed-scalar probe rows preserve actual arithmetic dtype, with independent
Decimal oracle sign/representability/no-op tests included in focused suite.
This is not a GPU, full CI, G3, or scientific performance claim.

Sealed independent receipt commit `21a7d29d1fb3000e53e71dcd97e557c1115fb5cc`,
manifest SHA256 `3033ff247f643a03b061db03770fffc6cb7ee44b6024fe3b3c2ce425ff24b812`.
The separate evidence bundle is not included in the runtime release.

Use `python -m tools.probes.prepare_wave42_p1acls_source_qualification --record wave42-p1acls-155a038`
from a fresh checkout. Older generated directories are refused; all four older
setup helpers and the legacy standalone guard remain byte-identical. New
namespace checks exact native aggregate on fresh import, not each physical
tick. Already-imported stale modules are not claimed to be revoked by this
setup; use a fresh process/checkout after changing source. Unknown aggregates,
native/helper bytes, and source records are refused before materialization.
