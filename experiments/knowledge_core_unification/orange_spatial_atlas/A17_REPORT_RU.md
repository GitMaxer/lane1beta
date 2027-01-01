# A17 · Source-current temporal rotor topology

Separate local session owner for 16 nonempty measured angular segments.
Each segment has same declared source, contiguous start/count, distinct
witness and hash of measured increments. Opaque path identity separate
from endpoint; two identities may have identical rotors. Source receipt
binds topology and content separately plus monotonic per-path revision.
Local correction must supply same source/time/count interval and new
witness; arbitrary splice or reversed intervals cannot claim observed
topology. Old witness cannot re-enter after correction, old leases refuse,
unrelated path reads retain exact coordinates. Retired identity cannot
re-register. Compact path transport is available but its wire checksum
is not source authority; current lease is required to obtain it. No
external authentication or native permission. Empty segments refused
in this observed-source contract even though numerical path allows them.

Unit test initially exposed scipy read-only input refusal; fixed by
temporary copy in numerical product, immutable source storage maintained.
24/24 whole Atlas focused tests. Actual HAPT correction with same interval
and explicit changed calibration receipt to follow; no claim that a
synthetic splice is a measured physical path.
