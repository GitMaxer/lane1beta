"""Exact width-two count metrics and pinned advisory portability artifacts."""
import gzip
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).parent

def test_gy33_archive_integrity():
    rows=json.loads((HERE/'GY33_BENCHMARK_ARCHIVES.json').read_text())
    assert len(rows)>=7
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

def test_portable_advisor_actual_raw_parity():
    a=json.loads(gzip.decompress((HERE/'TYPED_VOI_ADVISORY_RESULTS.json.gz').read_bytes()))
    b=json.loads(gzip.decompress((HERE/'TYPED_VOI_ADVISORY_PORTABLE_RESULTS.json.gz').read_bytes()))
    assert a['module_sha256']['fixture_voi_action_menu.py']==b['module_sha256']['fixture_voi_action_menu.py']
    assert a['module_sha256']['typed_voi_advisory.py']=='53bc4757d837be6e3b87c16adfbdc6c4d4922dd11e99a242130d290f981e5193'
    assert b['module_sha256']['typed_voi_advisory.py']=='d0cc7600cc740428882eca9304ad9ec62a7288a60332c83a4a11a1bfb9867596'
    b['module_sha256']['typed_voi_advisory.py']=a['module_sha256']['typed_voi_advisory.py']
    assert a==b

def test_portable_package_actual_raw_parity():
    a=json.loads(gzip.decompress((HERE/'TYPED_VOI_ADVISORY_PORTABLE_RESULTS.json.gz').read_bytes()))
    b=json.loads(gzip.decompress((HERE/'TYPED_VOI_ADVISORY_PACKAGE_RESULTS.json.gz').read_bytes()))
    assert a['source_sha256'] != b['source_sha256']
    b['source_sha256']=a['source_sha256']
    assert a==b
