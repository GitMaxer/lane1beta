# G79 — intrinsic progressive reading: strong code, small policy gain
True nested triangular paths read by explicit prefix callback,
initial 18 bits at 9 facets, 3 facet refinements per round,
strict early stop, unknown never a point. Active uses only
already revealed geometry, static uses known anchors, uniform
balanced. Actual MHEALTH 864 held candidates in six fresh
actor-disjoint folds, simulated exact prefix observations.

| Budget | Triangle uniform strict/mean bits | Triangle static | Triangle active | Box uniform |
|---:|---:|---:|---:|---:|
|26|592 /21.49|592 /21.49|599 /21.48|—|
|54|748 /27.81|759 /27.73|758 /27.60|662 /36.64|
|108|837 /31.82|837 /31.62|838 /31.27|791 /44.84|

Zero false strict. At 108, static triangle +46 vs box and 29.5%
lower mean actual bits, CPU3.35 vs4.83s (1.44×). Active +1 vs
static, 1.1% fewer bits, CPU3.73s (slower); not a material
reason to default complex active selection. Intrinsic code plus
early stop is the promising mechanism. Prefix callback simulated,
not measured HKB reads or native behavior.
