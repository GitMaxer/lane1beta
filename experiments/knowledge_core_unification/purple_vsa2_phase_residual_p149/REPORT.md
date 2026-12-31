# P149 — Causal phase-residual credit: promising diagnostic, NO-GO for adoption

Native Flat and real trainer, six arms, 1988 physical ticks; unit tests 2/2. Features used only for local learning; original forward/teacher/error/vocab/EOS path unchanged. Norm match checked on every actual W event. No future samples in running phase means.

| Seed | Arm | Residual applied/events | Old train before→after | New train | New held | W norm sum |
|---|---|---:|---:|---:|---:|---:|
|10591|opposite|36/39|0→2|2/8|3/8|12.7297|
|10591|pooled|30/32|0→1|0/8|2/8|10.3229|
|10591|stock|0/44|0→0|0/8|0/8|14.3520|
|10601|opposite|25/28|0→0|0/8|1/8|9.1409|
|10601|pooled|25/27|0→0|1/8|2/8|8.7893|
|10601|stock|0/28|0→0|0/8|0/8|9.1355|

Stock 0/32 new free responses; opposite phase 6/32 and pooled centroid 5/32, both better than stock but opposite only beats pooled on one seed. Old acquisition gate fails on all six, old held after 0. No claim of robust semantic acquisition; observed onset/termination gains are conditional. These results favor eligibility geometry over simple optimizer amplitude, but generic decorrelation is a strong alternative explanation. Follow-up independent subspace control preregistered. No default.
