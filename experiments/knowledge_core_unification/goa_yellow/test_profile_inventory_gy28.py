"""Frozen exact GY27/GY28 profile boundary and isolated smoke artifacts."""
import gzip,json,unittest
from pathlib import Path
try:
    from .profile_inventory_gy28 import BASE,PATCH
except ImportError:
    from profile_inventory_gy28 import BASE,PATCH
HERE=Path(__file__).parent

def read(name):
    p=HERE/name
    if p.is_file():return json.loads(p.read_bytes())
    return json.loads(gzip.decompress((HERE/(name+'.gz')).read_bytes()))

class TestProfiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base=read('PROFILE_GY27_INVENTORY.json')
        cls.new=read('PROFILE_GY28_INVENTORY.json')
        cls.smokes={n:{x['profile']:x for x in read(f'PROFILE_GY{n}_SMOKE_RESULTS.json')} for n in (27,28)}

    def test_exact_commit_and_patch_sources(self):
        self.assertEqual(self.base['commit'],BASE)
        self.assertEqual(self.new['commit'],'2aa4e4987254cce932882621babfef59ab1792f5')
        self.assertTrue(self.new['commit_tree_snapshot'])
        self.assertIsNone(self.new['overlay'])
        self.assertEqual({k:self.new['sources'][k]['sha256'] for k in PATCH},PATCH)
        self.assertEqual(set(self.new['sources'])-set(self.base['sources']),{'view_digest_stream'})
        self.assertEqual({k for k in self.base['sources'] if self.base['sources'][k]['sha256']!=self.new['sources'][k]['sha256']},{'large_cardinality_admission'})

    def test_all_closures_and_smokes(self):
        for n,x in ((27,self.base),(28,self.new)):
            union=set()
            for k,p in x['profiles'].items():
                union.update(p['modules'])
                self.assertFalse(p['testlike'])
                self.assertFalse(p['scc_eager'])
                s=self.smokes[n][k]
                self.assertTrue(s['ok'])
                self.assertLessEqual(set(s['loaded']),set(p['modules']))
                self.assertEqual(set(s['loaded'])|set(s['unloaded']),set(p['modules']))
            self.assertEqual(union,set(x['sources']))
            self.assertEqual(len(union),x['union_module_count'])
            self.assertEqual(len(x['external_manifest_blobs']),62)
            self.assertEqual(len(x['reviewed_abi_dynamic_targets']),3)
            self.assertTrue(all(v['matches'] for v in x['reviewed_abi_dynamic_targets'].values()))

    def test_restricted_fast_and_stream_boundaries(self):
        for k in ('fast_visible_observed','fast_visible_observed_conservative','fast_lawless_strict'):
            self.assertEqual(self.base['profiles'][k]['modules'],self.new['profiles'][k]['modules'])
            self.assertNotIn('cognitive_menu',self.new['profiles'][k]['modules'])
            self.assertNotIn('view_digest_stream',self.smokes[28][k]['loaded'])
        for k in ('large_cardinality_legacy_direct','public_dispatch_legacy_only'):
            self.assertNotIn('view_digest_stream',self.new['profiles'][k]['modules'])
            self.assertIn('streaming_digest_unavailable',[r[1] for r in self.smokes[28][k]['receipts']])
        for k in ('large_cardinality_stream_direct','public_dispatch_full'):
            self.assertIn('view_digest_stream',self.new['profiles'][k]['lazy_only'])
            self.assertNotIn('view_digest_stream',self.new['profiles'][k]['eager_modules'])
            self.assertIn('view_digest_stream',self.smokes[28][k]['loaded'])
            receipts={r[0]:r[1:] for r in self.smokes[28][k]['receipts']}
            self.assertEqual(receipts['legacy_cardinality'],receipts['stream_cardinality'])
            self.assertIn('stream_before_success',receipts)

    def test_fixture_native_boundaries(self):
        r=self.smokes[28]['fixture_law_external_issuer']['receipts']
        self.assertEqual(sum(x[0]=='actual_author_fixture_law' and x[1]=='fixture_current_verified' for x in r),2)
        self.assertEqual(sum(x[0]=='copied_law_receipt' and x[1]=='refused' for x in r),2)
        for k in ('native_readonly_preflight','native_hard_abi_preflight'):
            r=self.smokes[28][k]['receipts']
            self.assertEqual(sum(x[1]=='missing_external_authority_refused' for x in r),2)
            self.assertIn('missing_binding_refused',[x[1] for x in r])
            self.assertFalse(any(x.startswith(('ziwago','numpy','torch')) for x in self.smokes[28][k]['imported_external']))

if __name__=='__main__':unittest.main()
