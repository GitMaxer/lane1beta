# HDC217 — all-index balanced actual historical snapshot seek

Initial runner missing Path import fixed, no result used. Final 52/52 full original W digest seeks exact, all 13 actual lesson indices each format, predetermined shuffled order [12,7,0,9,6,11,5,8,2,3,10,1,4], rotated archive order for each. Source palette load once; external exact indexed archive open separately.

| Stride | Archive bytes additional to source palette | Mean / worst decoded frames | Median seek s | Max observed seek s |
|---|---:|---:|---:|---:|
|1|4,011,167|1/1|.353|2.519|
|4|1,359,469|2.38/4|.696|3.315|
|8|719,012|3.92/8|.739|5.840|
|13|399,421|7/13|1.244|7.972|

Full original W streaming digest verified after each decoded frame including initial source. Actual mean/worst frame count deterministic, timing concurrent actual native work and high variance. Stride8 is a reasonable storage-latency middle point for these 13 snapshots if eight-frame worst-case accepted; stride1 for strict one-frame access, stride13 for minimum archive. Do not equate this with full physical checkpoint or teacher history. No actual native restore authority.
