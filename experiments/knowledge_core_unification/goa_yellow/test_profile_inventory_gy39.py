"""Integrity checks for the exact published GY39 source-only profile archive."""
import gzip,hashlib,json,unittest
from pathlib import Path
HERE=Path(__file__).parent
def sha(x):return hashlib.sha256(x).hexdigest()
class GY39Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        a=(HERE/'PROFILE_GY39_INVENTORY.json.gz').read_bytes();b=(HERE/'PROFILE_GY39_SMOKE_RESULTS.json').read_bytes()
        assert sha(a)=='940cdd17029b474e3b86b7885fd95b2e3de12cd9bc45f52b3685f7f9634667a4'
        assert sha(b)=='408969beeec407a3215ad64c22a698b3477bb288af21c5d417702c507d47a64c'
        cls.x=json.loads(gzip.decompress(a));cls.r={v['profile']:v for v in json.loads(b)}
    def test_exact_published_tree(self):
        x=self.x;self.assertEqual(x['commit'],'e8355c1b588d7a58bb4cbf8405e67c369ded9a33')
        self.assertEqual(x['tree'],'25405565e4ebf74985d1bcc7491f6cb0fda2d45b')
        self.assertEqual(x['remote_same_tree_claim_external'],'4730b6d7c711259b4880baeb3ea66296621f9087')
        self.assertEqual(x['previous_gy36_pin']['remote'],'825972e486c8f8c46dba2d5e4ce6f4311184cac9')
        self.assertEqual((len(x['profiles']),x['union_module_count'],sum(r['bytes']for r in x['sources'].values())),(56,161,2476160))
    def test_all_minimal_smoke_paths(self):
        x=self.x;self.assertEqual(set(x['profiles']),set(self.r));self.assertTrue(all(v['ok']for v in self.r.values()))
        for k,p in x['profiles'].items():
            self.assertEqual(set(p['modules']),set(self.r[k]['loaded'])|set(self.r[k]['unloaded']))
            self.assertEqual(p['source_bytes'],sum(x['sources'][m]['bytes']for m in p['modules']))
            self.assertFalse(p['testlike'])
    def test_explicit_canonical_not_fast_default(self):
        x=self.x['profiles']
        self.assertEqual(x['canonical_lease_issue_only']['module_count'],5)
        self.assertNotIn('cognitive_menu',x['canonical_lease_issue_only']['modules'])
        self.assertNotIn('cognitive_menu',self.r['canonical_lease_issue_only']['loaded'])
        self.assertIn('cognitive_menu',self.r['canonical_lease_admitted_dispatch']['loaded'])
        for m in ('fast_visible_observed','fast_observed_sufficient_ladder','fast_observed_sufficient_head_only','observed_conjunctive_direct','public_dispatch_full'):
            self.assertNotIn('canonical_map_admission',x[m]['modules'])
            self.assertNotIn('canonical_map_admission',self.r[m]['loaded'])
    def test_exact_optional_transitive_and_typed_profiles(self):
        x=self.x['profiles']
        self.assertNotIn('compact_transitive_outline',self.r['transitive_outline_verbose_direct']['loaded'])
        self.assertEqual(set(x['transitive_outline_compact_direct']['modules'])-set(x['transitive_outline_verbose_direct']['modules']),{'compact_transitive_outline'})
        v=self.r['transitive_outline_verbose_direct']['receipts'][-1];c=self.r['transitive_outline_compact_direct']['receipts'][-1]
        self.assertEqual(v[-1],c[-1]);self.assertEqual((v[1],c[1]),(7139,2027))
        self.assertEqual(self.r['typed_voi_post_shared_direct']['receipts'][-1],['typed_post_shared',2204,1292,342,12])
        self.assertEqual((x['public_dispatch_full']['module_count'],len(x['public_dispatch_full']['eager_modules']),len(self.r['public_dispatch_full']['loaded'])),(119,101,117))
    def test_pins_and_no_unresolved_key_clusters(self):
        x=self.x
        self.assertTrue(all(v['matches']for v in x['reviewed_abi_dynamic_targets'].values()))
        self.assertEqual(x['frozen_policy']['bytes'],2776)
        for k in ('canonical_lease_issue_only','canonical_lease_admitted_dispatch','typed_voi_post_bound_direct','typed_voi_post_shared_direct','transitive_copy_cone_direct','transitive_outline_compact_direct','public_dispatch_full'):
            p=x['profiles'][k];self.assertFalse(p['unresolved_imports']);self.assertFalse(p['dynamic_calls'])
if __name__=='__main__':unittest.main()
