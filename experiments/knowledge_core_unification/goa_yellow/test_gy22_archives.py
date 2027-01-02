import gzip,hashlib,json
from pathlib import Path

def test_lossless_archive_and_pinned_profile():
    p=Path(__file__).parent
    for row in json.loads((p/'GY22_BENCHMARK_ARCHIVES.json').read_text()):
        z=(p/row['archive_name']).read_bytes()
        assert len(z)==row['compressed_bytes'] and hashlib.sha256(z).hexdigest()==row['compressed_sha256']
        raw=gzip.decompress(z)
        assert len(raw)==row['raw_bytes'] and hashlib.sha256(raw).hexdigest()==row['raw_sha256']
    inv=json.loads(gzip.decompress((p/'PROFILE_INVENTORY.json.gz').read_bytes()))
    assert inv['commit']=='9bfb4f5b59766ea1af9d54e620778a4418951498'
    assert len(inv['profiles'])==8 and inv['union_module_count']==111
    assert all(not x['testlike'] for x in inv['profiles'].values())
    smoke=json.loads((p/'PROFILE_SMOKE_RESULTS.json').read_text())
    assert len(smoke)==8 and all(x['ok'] for x in smoke)
