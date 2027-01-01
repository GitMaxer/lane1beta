# Y187 immutable packed blob-backed bank, qualified actual scores
A canonical verified V2 snapshot serves as immutable record
bytes instead of per-row Python Record/Binding objects.
Trusted digest and exact expected current Binding inventory
validated once on open; no mutable mmap or arbitrary provider.
Immutable bytes-backed uint32 row/offset index, exact current
owner/revision/epoch/thread/task/binding lookup checks, CPU
read lease exact type. Eight focused tests PASS (including
five previous score lease tests), both actual correction banks
36/36 each; all72 actual full score/read hashes exact to Y178,
one accepted projection per read; signed-zero bytes preserved.
Actual byte storage blob+8B/row:22,363/19,074 B, excluding
small object metadata. No runtime/native default integration.

Synthetic distinct source identities repeat actual72 correction
values and choices (same Y186 distribution), not native
knowledge scalability. Actual measured lookup and memory:
 
| Rows | Prior packed retained B | Compact retained incl blob B | Record/compact median4096 lookup ms | Compact verified open ms |
|---:|---:|---:|---:|---:|
|2048|2856278|1180194|132.26/60.01|177.10|
|16384|22905280|9438543|141.51/73.81|1469.18|
|32768|45957520|18884733|135.21/81.54|3092.49|

At16k −58.8% retained vs packed Record bank, −81.2% vs
equivalent FP32 Record; 1.92× sampled lookup. At32k −58.9%
retained vs packed Record, 1.66× lookup. Five alternating
lookup repetitions and sampled unique record byte parity;
external current registry bindings common excluded from
compact lifetime (ordinary bank retains its own Binding
objects); blob bytes explicitly included. One-time verified
open temporarily materializes validated records, at32k peak66.9MB
including blob (so not zero-copy restore). No whole-organism
RSS or native scale claim. No authority grant or main/shared.
