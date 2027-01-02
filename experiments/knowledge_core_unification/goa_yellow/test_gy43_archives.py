"""Frozen experiment archives are independently byte-qualified."""
import gzip
import hashlib
import json
from pathlib import Path


def test_gy43_archives():
    p = Path(__file__).parent
    records = json.loads((p / 'GY43_BENCHMARK_ARCHIVES.json').read_text())
    assert len(records) >= 16
    assert len({r['archive'] for r in records}) == len(records)
    for r in records:
        blob = (p / r['archive']).read_bytes()
        original = gzip.decompress(blob)
        assert len(blob) == r['archive_size']
        assert len(original) == r['original_size']
        assert hashlib.sha256(blob).hexdigest() == r['archive_sha256']
        assert hashlib.sha256(original).hexdigest() == r['original_sha256']


def test_current_optional_verifier_and_stream_source_pins():
    p = Path(__file__).parent
    for name, digest in {
        'multi_root_source_sensitivity.py': '984abbc22f77fbddbc20784f4ef9eaf62c0a749d68758d3a6b43b649bfd9a4b6',
        'source_scenario_quotient.py': '52549c9ea81557af8a346a2203b807e6700d099a0c391b5734ba1167c94bb29e',
        'multi_root_witness_envelope.py': '93ed30111ffcc1304ad18ee06fe4e4c464072a946328a2e8515f0c4d9548b94d',
        'multi_root_streaming_seal.py': '3133335b6021844981ba98059b9f70f873ff94be9620f0b61db2d925168e9232',
    }.items():
        assert hashlib.sha256(gzip.decompress((p / ('gy43_frozen_' + name + '.gz')).read_bytes())).hexdigest() == digest
