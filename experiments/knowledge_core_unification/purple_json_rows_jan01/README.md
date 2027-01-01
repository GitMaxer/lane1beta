# Transparent large JSON row groups
Large research raw files are canonical JSON, partitioned into ordinary independently parseable JSON row groups with path/start/count, per-fragment byte SHA-256 and length, ordered tree manifest, original exact byte SHA-256 and length. No compression, opaque archive or binary. Each part and manifest <=400,000 bytes. To check a published result without writing anything:

```sh
python -m experiments.knowledge_core_unification.purple_json_rows_jan01.transport verify experiments/knowledge_core_unification/purple_native_gram_jan01/result_26241.parts/manifest.json
```

Add `--output result_26241.json` to reconstruct exact original bytes. Use `split result.json` to generate groups for regenerated canonical `json.dumps(indent=2)+newline`; split refuses if byte-exact serialization is not possible. All six W35/W36 originals were independently compared byte-for-byte to untouched work results after reconstruction. Manifest and fragment files remain human-readable.
