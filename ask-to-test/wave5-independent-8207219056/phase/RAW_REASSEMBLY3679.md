# Exact raw reconstruction, seed3679
The full raw 7151-line JSONL is split into two independently hashed chunks of a single gzip stream (each chunk <48 MiB, gzip -n -1). Reconstruct losslessly:
```bash
cd run3679/raw_parts
sha256sum -c SHA256SUMS
cat fresh3679.jsonl.gz.part* | gzip -dc > ../fresh3679.jsonl
sha256sum ../fresh3679.jsonl
# 43b4d43c74a2df2d660f2c11b86fbe6af19dc93c3f83b7c1b44ccd8db36c010e
```
The SHA-256 of reconstructed raw was tested before publication. Retain every shard; a shard alone is not a full gzip file.
