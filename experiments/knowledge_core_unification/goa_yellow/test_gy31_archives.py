"""Exact current bounded-resource, hypothetical and factorized evidence."""
import gzip
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).parent

def test_gy31_archive_integrity():
    rows=json.loads((HERE/'GY31_BENCHMARK_ARCHIVES.json').read_text())
    assert len(rows)>=12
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

def test_root_factor_support_replay_exact_qualification_and_complete_cost():
    original=json.loads(gzip.decompress((HERE/'observed_factorized_support_metrics.json.gz').read_bytes()))
    root=json.loads(gzip.decompress((HERE/'ROOT_FACTORIZED_SUPPORT_REPLAY.json.gz').read_bytes()))
    assert all(original[k]==root[k] for k in original if k!='summary')
    assert len(original['summary'])==len(root['summary'])==1404
    diffs=[(a,b) for a,b in zip(original['summary'],root['summary']) if a!=b]
    assert len(diffs)==50
    assert all(a['complete']<a['attempts'] and all(a[k]==b[k] for k in a if k!='median_work') for a,b in diffs)
    assert max(abs(a['median_work']-b['median_work']) for a,b in diffs)==17.5
