# P72 reproduce

Supply the exact finalized P61 directory (`--p61`; manifest SHA256 `1fd45e0e6d7eef5f20e68e82050bf17589500aaa3a9e6e485c19ede91ba8492e`, runner `3b02950f52644e355a0271168212b33fb8ff61be9e81cb2c35dabe22d8b10272`). The replication refuses any modified file. Use same exact Blue/runtime helper pins, disposable public GPT2 assets, CPU Torch2.6.0+cpu, one thread and appropriately sized writable temporary volume from P61 REPRODUCE. No native runtime/source code modifications; the wrapper only fixes new local owner seed6101.

```sh
python run_replication.py --p61 "$P61" --repo "$REPO" --blue "$BLUE" --assets "$ASSETS" --out p72_native.jsonl
python "$P61/audit.py" --native p72_native.jsonl --archive-reference g13h.jsonl --out native_audit72.json
python "$P61/phase_audit.py" p72_native.jsonl --qualified native_audit72.json --out phase_audit72.json
python "$P61/compact.py" --native p72_native.jsonl --qualified native_audit72.json --compact compact72.json.gz --out compact_replay72.json
python compare_replication.py "$P61/native_audit.json.gz" native_audit72.json --out comparison.json
```

A refusal is a result, not license to tune seed, source or arm inventory. Comparison only proceeds on complete physical diagnostics and exact same source arms; eventless first decision stays unavailable. No semantic correctness labels. If compact files supplied, concatenate the ordered compact gzip parts, then replay using P61 validator as in the original protocol.
