"""Detached exact bounded input and filtered advisory parity."""
import gzip,json,os,unittest
from pathlib import Path
from unittest.mock import patch
import sys as _sys
_sys.path.insert(0,str(Path(__file__).resolve().parent))
try:
    try:
        from . import frozen_voi_zero_filter_shadow_guard as G
        from .frozen_voi_zero_filter_shadow import suggest_filtered
    except ImportError:
        import frozen_voi_zero_filter_shadow_guard as G
        from frozen_voi_zero_filter_shadow import suggest_filtered
finally:
    _sys.path.pop(0)
ROOT=os.environ.get('GOA_FROZEN_VOI_AUDIT_ARCHIVES')

class TestFilteredGuard(unittest.TestCase):
    def test_bad_length_no_delegate(self):
        for bad in (b'',b'0'*(G.POLICY_BYTES+1),bytearray(G.POLICY_BYTES)):
            with patch.object(G,'_suggest',side_effect=AssertionError('delegate invoked')):
                with self.assertRaises(ValueError):G.suggest_filtered_guarded((),bad)
        # Exact byte length but wrong hash still refused by original shadow.
        with self.assertRaises(ValueError):G.suggest_filtered_guarded((),b'0'*G.POLICY_BYTES)

    @unittest.skipUnless(ROOT,'requires exact authorized frozen archives')
    def test_original_filter_parity_1536(self):
        root=Path(ROOT);raw=G.load_frozen_guarded(root/'U16_FROZEN_SWITCH_POLICY.json')
        d=json.loads(gzip.decompress((root/'U16_ZERO_FILTER_VOI_RESULTS.json.gz').read_bytes()))
        n=0
        for r in d['rows']:
            if not r['eligible']:continue
            f=tuple(a['features'] for a in r['actions'])
            for mode in (False,True):
                z=G.suggest_filtered_guarded(f,raw,learn=mode)
                self.assertEqual(z,suggest_filtered(f,raw,learn=mode))
                self.assertFalse(any((z.authoritative_current_view,z.hkb_write_permitted,z.execution_permitted,z.production_admitted)))
                n+=1
        self.assertEqual(n,1536)

if __name__=='__main__':unittest.main()
