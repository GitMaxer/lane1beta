# Independent replay: exact discrete lineage vs raw numeric receipt

Original PR75 `99df739` did not preserve raw upstream `Answer` values; the published rows.csv SHA did not reproduce on the combined receiver. Original evidence and tests remain unchanged. Two local bce7df6 + PR73 + PR75 runs passed 396/396 focused tests and agreed on every discrete column in 2592 rows. Their local legacy SHA `85940280…` differs from peer `f2acc807…` exclusively in 1536 full-answer hashes. Cause of peer drift cannot be determined from hashes alone.

The new diagnostic v2 captures all 6048 complete A/guard/strict receipts, including ordered proof, exact identity/status/critical roots/geometry bins and raw finite IEEE hexadecimal candidate scores and direction values. On this host, switching OpenBLAS default to Nehalem produced exact structural SHA `5cd1a1d3466868673df310be2cff6a6a5bc4a693cce4253758e4c8541f797421` for both, 0 structural/metadata mismatches, 3228 numeric differences, max candidate score 5.960464477539063e-8, max direction 5.551115123125783e-17. This verifies a mechanism capable of changing full digests without changing decisions; it does not explain the missing peer numerical data exactly. Numeric tolerance never authorizes or replaces exact structure/proof or same-backend contract.

Lossless raw receipts are split into individually compressed blocks for portability; `manifest.json` pins each block and complete uncompressed bytes. Reassemble:

```sh
gzip -dc default-part-*.jsonl.gz > default-receipts.jsonl
gzip -dc nehalem-part-*.jsonl.gz > nehalem-receipts.jsonl
sha256sum *-receipts.jsonl
python ../lineage_capture_v2.py --compare default-receipts.jsonl nehalem-receipts.jsonl
```

The comparison is diagnostic only. External origin labels do not establish true independence, native knowledge or execution authority.
