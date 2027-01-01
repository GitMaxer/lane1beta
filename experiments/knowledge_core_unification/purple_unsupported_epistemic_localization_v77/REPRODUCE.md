# Reproduction
Pure Python3 + NumPy; exact P60 A144 raw gzip archive is the input, decompressed SHA256 `db5667b2b3ba7d8cd3c7d035d0b158a894e7911f50a64a50743df28cc8dc1b7f`. Full original donor retained separately; compact P60 results/manifest and fixed native-generation reproduction are in P60. A fresh P60 run may vary in raw metadata, and this exact archive auditor deliberately rejects different raw hashes. No fabricated raw result or inferred missing authority.

```bash
export P77_RAW=/path/to/exact/P60/a144.jsonl.gz
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python -m unittest -v test_audit
python audit.py "$P77_RAW" --out /tmp/p77-result.json
cmp /tmp/p77-result.json results.json
sha256sum -c SHA256SUMS
```

Source-status interpretation is explicitly tied to the common `f8f9b593cfa7ca02b262ea1a1557b2f577fdfde8` native experimental reader implementations, which were independently matched to P60's source-pins file. This audit is read-only and uses actual raw receipt bytes; it does not execute or edit the native runtime.
