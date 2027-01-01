# HDC104 — pre-B multi-state robust identity mask geometry

Four independent archived seeds and one dependent HDC22 8921. All three pre-B actual observation snapshots A2/A4/A6 eligible; 96 weighted same-state pairs, 288 cross-state pairs per panel. No future checkpoint/held fit. Fixed bank64 and four sweeps. Held-vs-held mean absolute cross cosine median:

| Phase | Fixed | Current-only greedy | Multi-state same greedy | Multi-state cross greedy | Multi-state sham |
|---|---:|---:|---:|---:|---:|
| A6 |.21149|.00173|.00115|.00169|.11286|
| B1 |.07920|.02818|.03711|.02375|.05853|
| B3 |.08264|.04547|.03747|.03455|.06366|

Cross-state greedy improves future B3 over current greedy on three of four independent seeds; 8981 worsens .0455→.0525, earlier bank selection .0078 stronger still. Same-state greedy 8923 worsens to .0977. Current HDC103 remains preregistered current-only actual native candidate, not silently switched after archive test. Robust cross-state is a promising second experimental option, not universal; evaluate actual behavior first. No additional learned identity rekey or fact authority. Design ~30–34ms CPU under ongoing workloads.
