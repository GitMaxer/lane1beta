# Y205 exact block elision for exploratory grouped source vectors
Optional packed-body wrapper removes zero-valued blocks, preserves exact
IEEE signed zeros in float codecs with a bitmask, otherwise leaves original
packed payload untouched. Reconstructs original chosen payload bytes,
scale, error and full digest. All144 source rows across four candidate
cohorts preserve original packed/decoded bytes (whole-zero records retain
existing original mask). Three focused all-codec, no-saving and malformed
tests PASS. No new quantization error or change in numerical winner proof.

| Cohort / candidate | original packed body B | block-elided body B | rows elided | median original→elided decode ms (31 alternating runs) |
|---|---:|---:|---:|---:|
|3803 group LP|20847|16670|25|.624→.764|
|3803 transition grid|18168|16259|8|.557→.611|
|3809 group LP|14007|9353|32|.631→.750|
|3809 transition grid|14576|11774|14|.592→.647|

Combined group bodies34,854→26,023B (−25.34%); simple grid32,744→28,033B
(−14.39%); these are candidate correction payload bytes, not total
native memory. Isolated decode slightly slower: roughly .05–.14ms
for a whole36-row cohort, no end-to-end timing claim. Initial duplicate
decode removed after measurement; final single decode retained and
retested. Future grouped native correction is not proven. Keep this
as optional detached body codec, no snapshot format or default
change until genuine native group read qualification.
