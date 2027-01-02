"""Exact frozen conflict, insertion and optional read evidence."""
import gzip
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).parent
def test_gy34_archive_integrity():
    rows=json.loads((HERE/'GY34_BENCHMARK_ARCHIVES.json').read_text())
    assert len(rows)>=15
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
        elif r['original'].endswith('.py'):
            compile(decoded,r['original'],'exec')
def test_profile_gy33_root_exact_non_timing_output():
    a=json.loads((HERE/'PROFILE_GY33_SMOKE_RESULTS.json').read_text())
    b=json.loads(gzip.decompress((HERE/'ROOT_PROFILE_GY33_SMOKE_REPLAY.json.gz').read_bytes()))
    assert len(a)==len(b)==31
    assert all(x['ok'] and {k:v for k,v in x.items() if k!='child_seconds'}=={k:v for k,v in y.items() if k!='child_seconds'} for x,y in zip(a,b))
