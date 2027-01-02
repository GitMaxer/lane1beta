"""Detached bounds/semantic parity; no HKB/native or provider calls."""
import gzip,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
try:
    from . import frozen_voi_shadow_guard as G
    from .frozen_voi_shadow import suggest
except ImportError:
    import frozen_voi_shadow_guard as G
    from frozen_voi_shadow import suggest

ROOT=os.environ.get('GOA_FROZEN_VOI_AUDIT_ARCHIVES')

class TestGuard(unittest.TestCase):
    def test_bad_length_refused_before_hash_or_old_shadow(self):
        for bad in (b'',b'x'*100000,bytearray(G.POLICY_BYTES)):
            with patch.object(G,'_suggest',side_effect=AssertionError('shadow invoked')):
                with self.assertRaises(ValueError):G.suggest_guarded((),bad)
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'art';p.write_bytes(b'0'*(G.POLICY_BYTES+1))
            with patch.object(G,'sha256',side_effect=AssertionError('hash invoked')):
                with self.assertRaises(ValueError):G.load_frozen_guarded(p)
            p.write_bytes(b'0'*G.POLICY_BYTES)
            with self.assertRaises(ValueError):G.load_frozen_guarded(p)
            p.write_bytes(b'0'*G.PRIOR_GZIP_BYTES)
            with self.assertRaises(ValueError):G.verified_prior_buffer(p)

    @unittest.skipUnless(ROOT,'requires exact authorized frozen archives')
    def test_exact_shadow_parity_830(self):
        root=Path(ROOT);raw=G.load_frozen_guarded(root/'U16_FROZEN_SWITCH_POLICY.json')
        d=json.loads(gzip.decompress((root/'U16_SWITCH_COHORT_RESULTS.json.gz').read_bytes()))
        n=0
        for r in d['cohort']+d['broad']:
            if not r['eligible']:continue
            f=tuple(a['features'] for a in r['actions'])
            z=G.suggest_guarded(f,raw)
            self.assertEqual(z,suggest(f,raw))
            self.assertFalse(any((z.authoritative_current_view,z.hkb_write_permitted,z.execution_permitted,z.production_admitted)))
            n+=1
        self.assertEqual(n,830)

    @unittest.skipUnless(ROOT,'requires exact authorized frozen archives')
    def test_verified_prior_no_path_reopen(self):
        root=Path(ROOT);p=root/'U16_TIGHT_REACH_VOI_RESULTS.json.gz'
        def pretend_existing_parity(reference,f,champ,tab):
            self.assertNotIsInstance(f,(str,Path))
            with gzip.open(f,'rt') as s:d=json.load(s)
            self.assertFalse(d['cal_pass'])
            return len(d['parts']['fit'])
        self.assertEqual(G.call_verified_prior_parity(pretend_existing_parity,None,p,'guarantee',{}),64)
        with tempfile.TemporaryDirectory() as t:
            bad=Path(t)/'prior';bad.write_bytes(b'x'*G.PRIOR_GZIP_BYTES)
            with self.assertRaises(ValueError):
                G.call_verified_prior_parity(lambda *_:self.fail('called on bad gzip'),None,bad,'guarantee',{})

if __name__=='__main__':unittest.main()
