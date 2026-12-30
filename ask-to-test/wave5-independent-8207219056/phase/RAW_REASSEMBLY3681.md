# Exact raw reconstruction, seed3681
The full raw 8340-line JSONL is split into two independently hashed chunks of a single gzip stream (each chunk <48 MiB, gzip -n -1). Reconstruct losslessly:
```bash
cd run3681/raw_parts
sha256sum -c SHA256SUMS
cat fresh3681.jsonl.gz.part* | gzip -dc > ../fresh3681.jsonl
sha256sum ../fresh3681.jsonl
# 81cf2946f690b2a54be811457ef59168fc3797062f358d52147dcb656f7ea878
```
The SHA-256 of reconstructed raw was tested before publication. Retain every shard; a shard alone is not a full gzip file.
