# HDC226 — shared odd W + source-private even absolute columns

New paired clustered synthetic data seeds22611/22613, center rho .93/.98, fixed 256 features shared 3N output vocabulary (N64/128), 2 train noisy pairs/prototype, 3 held pairs each noise .45/.75, two widths64/192 and128/128, same initialized native basis22201 plus Gaussian control. No forced answer or source target in routing. 9,216 held examples per task/mode/width per basis across 16 held panels. Four equal source lesson waves each; all non-MAP protected variants share the same A even training. B uses pure odd, frozen-even mixed read/odd update, private full mixed, or equivalent split private even after shared odd update. Private payload is explicitly additional logical FP64 absolute feature-column bytes + int64 index; not same storage budget, not process RSS or energy.

| Native basis; odd/even64/192 | A before→after | B after | additional private payload mean |
|---|---:|---:|---:|
| Typed operation MAP |5088→5043/9216|4906/9216 (53.23%)|0|
| Parity route |6162→6162 exact|3595 (39.01%)|0|
| Frozen even mixed read |6162→6162 exact|3936 (42.71%)|0|
| Private full mixed correction |6162→6162 exact|5110 (55.45%)|576,708 B|
| Shared odd + private even |6162→6162 exact|5110 (55.45%)|433,092 B|

| Native basis; odd/even128/128 | A before→after | B after | additional private payload mean |
|---|---:|---:|---:|
| Typed operation MAP |4824→4699/9216|4907 (53.24%)|0|
| Parity route |5926→5926 exact|4067 (44.13%)|0|
| Frozen even mixed read |5926→5926 exact|4078 (44.25%)|0|
| Private full mixed correction |5926→5926 exact|5041 (54.70%)|581,591 B|
| Shared odd + private even |5926→5926 exact|5041 (54.70%)|291,927 B|

Every 16 held panel/basis/width has bitwise exact old A full score tensors for all protected variants, and identical full B reconstruction score SHA for private-full vs split-even. Native 64/192 private split recovers directed performance from39.01%→55.45%, exceeds observed ordinary MAP53.23%, preserves all6,162 previously correct invariant A; reducing private payload by24.90%. At128/128 private payload −49.81% with exact reconstruction. Gaussian control independently repeats: 64/192 B40.81→57.28%, A6162 exact;128/128 B45.30→53.72%, A5722 exact. These are fixed synthetic feature/source-operation conditions, at additional storage cost. No comparison to production memory footprint.

Mechanism: W_shared = W_A on even rows, W_B on odd rows. Authorized B private even payload contains the **absolute** W_B values in changed columns (rather than rounded subtraction). B materializes exactly W_B; A sees shared W_A even exactly because its declared invariant query has odd coordinates zero. Source gating must be independently verified and bank current; otherwise private payload cannot be admitted. This is complementary to HDC174 source-private native bank and prior exact source-dependency contracts, not replacement of them. A real organism's feature vectors can drift even within the invariant sector, and shared odd updates can overwrite other oriented tasks. Those open barriers must be tested separately. No native language/energy claim or automatic defaults.

[Raw evidence](HDC226_RESULTS.json), [preregistration](HDC226_PREREG.md). 2 component tests passed. HDC223 real fresh four-arm ONSET training remains separately in progress.
