# Y182 lossless V2 metadata deduplication
Same two qualified actual source banks,72 rows, exact
V1 snapshot digest matches Y181. V2 removes only deterministic
derived packed digest + record seal (64 B/row); both reconstructed
identically on load. Full externally trusted snapshot digest,
current exact source Binding inventory, W revision and registry
epoch checks unchanged. Explicit V2 writer, V1 default and read
compatibility unchanged. Seven focused V1/V2 tests PASS.
 
| Seed | Original V1 bytes | V2 bytes | Equal FP32 V2 bytes | Restore median V1/V2 ms |
|---|---:|---:|---:|---:|
|3803|24379|22075|79412|2.885/3.130|
|3809|21090|18786|79412|2.948/3.216|

2304 B exact saving each (−9.45%/−10.92% vs packed V1),
whole V2 snapshot −72.20%/−76.34% vs equivalent all-FP32 V2,
modest +0.25/+0.27ms restore overhead across11 alternating
actual source-bank restores (cold component only).
V2 reload reserializes exact V1 and V2 bytes, all72 actual
source and read/complete score hashes parity to Y181/Y178,
one accepted full CPU projection, no semantic or native memory
claim. Explicit storage format candidate; native authority,
revision ownership and default path unchanged.
