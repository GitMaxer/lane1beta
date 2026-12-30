# Exact raw reconstruction, V18 exposed3679 historical gate refusal
```bash
cd runV18/raw_parts
sha256sum -c SHA256SUMS
cat v18_exposed3679.jsonl.gz.part* | gzip -dc > ../v18_exposed3679.jsonl
sha256sum ../v18_exposed3679.jsonl
# e7141b5100a7fdbe2271a7d13c3110edf2e930e68c1b4c9cb812d1182f97c278
```
Original raw 1248 rows; gzip shard compressed with gzip -n -1, losslessly reconstructed. One shard <48MiB. Exact prior 3679 reference remains separate.
