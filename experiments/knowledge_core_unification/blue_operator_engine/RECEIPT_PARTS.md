# Large exact receipt reconstruction (stage 4)

The two native factorial receipts are byte-identical XZ streams split
into parts smaller than 600 KiB for the publishing interface. Parts are
not individually XZ streams. Use `factorial_receipt_parts.json` to verify
SHA256 of each shard and final stream, or reconstruct:
```sh
cat native_evidence_native_bank_12167.json.xz.part* > native_evidence_native_bank_12167.json.xz
cat native_evidence_native_bank_12171.json.xz.part* > native_evidence_native_bank_12171.json.xz
xz -t native_evidence_native_bank_12167.json.xz
xz -t native_evidence_native_bank_12171.json.xz
```
Original bytes verified before publication; only these split versions
are stored. The native chart full trace receipts use separately verified
packed lossless typed JSON shards; follow NATIVE_CHART_REPORT and
the `native_chart_evidence_*_manifest.json` files.
