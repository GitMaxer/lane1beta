# Y186 storage stress with synthetic distinct identities
Actual 72 qualified correction vectors and chosen codecs
repeated under synthetic distinct row/source/digest names;
not actual knowledge scale, recall or native performance.
Equivalent immutable FP32 record versus packed-only store,
V2 complete snapshot, verified sampled byte-exact decode.
 
| Rows | FP32 retained Python B | Packed retained Python B | FP32 V2 bytes | Packed V2 bytes |
|---:|---:|---:|---:|---:|
|256|778082|351496|564466|146597|
|2048|6280474|2856278|4516874|1163216|
|16384|50312674|22905280|36148474|9306893|
|32768|64MiB payload cap exceeded|45957520|not allocated|18622027|

At16384, packed retained−54.5%, complete snapshot−74.3%;
packed payload7,126,087 B, 32,768 packed payload14,249,401 B.
Packed build/restore slower (32k build4.79s/restore2.83s;
timed4096 sampled lookups145.1ms); at16k FP32 vs packed
136.9/145.4ms same lookup count. Exact sampled unique
3,587/3,847 at16k/32k (no native query authority).
Raw FP32 theoretical32768×2072 >64MiB enforced cap; no
need allocate rejected oversized bank, bounded small rejection
test succeeds. V2 metadata and retained sizes measured, not
whole-model RSS. No activation.
