"""Small independent integrity fixtures; no native simulation."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from .verify_cycle import verify_evidence


def spec(data):
    return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(),
            'git_blob': hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()}


class VerifyCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.ledger = {'physical_runs': [{'id': 'fresh-a', 'ticks': 4}],
                       'distinct_verified_physical_ticks': 4}
        self.write_ledger()
        (self.root/'x').write_bytes(b'current')
        self.manifest('INITIAL_MANIFEST.json', {'x': spec(b'old')})
        self.manifest('STAGE2_MANIFEST.json', {'x': spec(b'current')})

    def manifest(self, name, files):
        (self.root/name).write_text(json.dumps({'files': files}))

    def write_ledger(self):
        (self.root/'cycle_ledger.json').write_text(json.dumps(self.ledger))

    def test_latest_revision(self):
        out = verify_evidence(self.root)
        self.assertEqual(out['stage_manifests'], 2)
        self.assertEqual(out['latest_stage_files'], 1)
        self.assertEqual(out['distinct_verified_physical_ticks'], 4)

    def test_corrupt_blob_refuses(self):
        (self.root/'x').write_bytes(b'altered')
        with self.assertRaises(ValueError):
            verify_evidence(self.root)

    def test_duplicate_ticks_refused(self):
        self.ledger['physical_runs'].append({'id': 'fresh-a', 'ticks': 4})
        self.ledger['distinct_verified_physical_ticks'] = 8
        self.write_ledger()
        with self.assertRaises(ValueError):
            verify_evidence(self.root)

    def test_missing_index_entry_refused(self):
        (self.root/'evidence_index.json').write_text(json.dumps(
            {'files': [{'file': 'missing', 'bytes': 1, 'sha256': hashlib.sha256(b'x').hexdigest()}]}))
        with self.assertRaises(ValueError):
            verify_evidence(self.root)

    def test_byte_shards_verify_without_monolith(self):
        stream = b'a' + b'bcd'
        entries = []
        for i, data in enumerate((b'a', b'bcd')):
            name = 'piece'+str(i)
            (self.root/name).write_bytes(data)
            entries.append({'name': name, **spec(data)})
        (self.root/'example_receipt_parts.json').write_text(json.dumps(
            {'logical': {**spec(stream), 'parts': entries}}))
        (self.root/'example_index.json').write_text(json.dumps(
            {'files': [{'file': 'logical', 'bytes': len(stream),
                        'sha256': hashlib.sha256(stream).hexdigest()}]}))
        out = verify_evidence(self.root)
        self.assertEqual(out['logical_byte_streams'], 1)
        self.assertFalse((self.root/'logical').exists())
