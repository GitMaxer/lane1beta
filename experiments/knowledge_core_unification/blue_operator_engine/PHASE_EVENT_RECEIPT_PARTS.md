# Phase/event large receipts

All five original XZ streams are stored losslessly as contiguous binary
parts and SHA256-verified in phase_event_receipt_parts.json. Individual
part files are not separately decompressible. Reassemble the originals
(with no overwrite of a different existing file):
```sh
python reconstruct_receipts.py phase_event_receipt_parts.json --out .
```
Then use exact filenames listed in the native phasor and physical event
reports. Physical event audit uses the same primary native phasor ticks;
do not double count them as extra physical computation. All parts and
the reconstructed streams verified byte-identical before publication.
