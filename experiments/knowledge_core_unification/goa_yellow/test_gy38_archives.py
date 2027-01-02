"""Frozen typed end-to-end, guarded local and episodic exact source evidence."""
import gzip
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).parent
def test_gy38_archive_integrity():
    rows=json.loads((HERE/'GY38_BENCHMARK_ARCHIVES.json').read_text())
    assert len(rows)>=19
    assert len({r['original'] for r in rows})==len(rows)
    for r in rows:
        encoded=(HERE/r['archive']).read_bytes()
        decoded=gzip.decompress(encoded)
        assert len(encoded)==r['archive_size']
        assert len(decoded)==r['original_size']
        assert hashlib.sha256(encoded).hexdigest()==r['archive_sha256']
        assert hashlib.sha256(decoded).hexdigest()==r['original_sha256']
        if r['original'].endswith('.json'):
            assert json.loads(decoded)
        elif r['original'].endswith('.jsonl'):
            assert all(json.loads(x) for x in decoded.splitlines())
        elif r['original'].endswith('.py'):
            compile(decoded,r['original'],'exec')
