"""Small independent integrity fixtures; no native simulation."""
import hashlib
import json
import lzma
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


    def test_compressed_raw_sha_is_verified(self):
        raw = b'logical receipt'
        packed = lzma.compress(raw)
        (self.root/'data.xz').write_bytes(packed)
        row = dict(file='data.xz', compressed_bytes=len(packed),
                   compressed_sha256=hashlib.sha256(packed).hexdigest(),
                   raw_bytes=len(raw), raw_sha256=hashlib.sha256(raw).hexdigest())
        p = self.root/'raw_manifest.json'
        p.write_text(json.dumps({'files': [row]}))
        self.assertEqual(verify_evidence(self.root)['evidence_declarations'], 1)
        row['raw_sha256'] = '0'*64
        p.write_text(json.dumps({'files': [row]}))
        with self.assertRaises(ValueError):
            verify_evidence(self.root)

    def test_domain_summary_reconstructs_without_monolith(self):
        domain = {'name': 'held', 'widths': [256]}
        (self.root/'domain.json').write_text(json.dumps(domain))
        reconstructed = {'domains': [domain], 'new_physical_ticks': 0}
        canonical = json.dumps(reconstructed, sort_keys=True,
                               separators=(',', ':'), allow_nan=False).encode()
        row = dict(file='summary.json', bytes=123, sha256='0'*64,
                   parts=['domain.json'], canonical_logical_sha=hashlib.sha256(canonical).hexdigest())
        p = self.root/'domain_summary_manifest.json'
        p.write_text(json.dumps([row]))
        self.assertEqual(verify_evidence(self.root)['evidence_declarations'], 1)
        (self.root/'domain.json').write_text(json.dumps({'name': 'wrong'}))
        with self.assertRaises(ValueError):
            verify_evidence(self.root)

    def test_held_owner_summary_reassembles(self):
        head = {'fit_owners': [1]}
        held = {'owner': 2, 'candidates': []}
        parts = []
        for name, value in (('header.json', head), ('held.json', held)):
            raw = json.dumps(value).encode()
            (self.root/name).write_bytes(raw)
            parts.append(dict(file=name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()))
        full = {**head, 'held': [held]}
        canonical = json.dumps(full, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        group = dict(full_local_summary={'file': 'whole.json', 'bytes': len(canonical), 'sha256': hashlib.sha256(canonical).hexdigest()},
                     header='header.json', held_order=['held.json'],
                     canonical_logical_sha=hashlib.sha256(canonical).hexdigest(), parts=parts)
        p = self.root/'held_summary_manifest.json'
        p.write_text(json.dumps(group))
        self.assertEqual(verify_evidence(self.root)['evidence_declarations'], 2)
        group['held_order'] = ['header.json']
        p.write_text(json.dumps(group))
        with self.assertRaises(ValueError):
            verify_evidence(self.root)
