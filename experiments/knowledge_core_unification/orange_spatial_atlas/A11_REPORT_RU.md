# A11 · Actual source-window correction and nested geometry lifecycle

Same pinned UCI HAPT source as A07, DOI https://doi.org/10.24432/C54G7M,
CC BY 4.0, SHA4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09.
29 participants, 174 actual selected events, 3 geometry owners/layouts
(local/bridge/dense). The base correction replaces a measured 64-sample
before window with the actual last 32 samples, not an invented number.
Extensions supplied from actual first-half/last-half motion channel
means. These are separately identified observations of the same event,
not statistically independent witnesses or semantic correction.

87 records revised per owner, alternating 87 independent records untouched.
All revised base C exactly match canonical re-encode. New extra from the
actual later window, not C64 inversion, 256/512 prefix checked bitwise.
Then revert to original measurement, old leases still rejected.

Totals: 261 corrections/reversions; 522 stale lease refusals, 522
retired/missing extension refusals; 5220 protected base coordinates,
66,816 exact nested prefix coordinates (256 each), 133,632 independent
coordinates exactly unchanged/readable. 261 exact restored base values.
No native permission, no claim of external authentication. Source raw
archive stays outside repo. 18/18 Atlas focused tests after A10/A11.
Reproduce module benchmark_source_atlas --hapt pinned archive.
