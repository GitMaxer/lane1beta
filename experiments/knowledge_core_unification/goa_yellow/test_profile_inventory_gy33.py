"""Archived exact tree and source-only smoke contract; not runtime authority."""
import json,gzip,unittest
from pathlib import Path
from hashlib import sha256
HERE=Path(__file__).parent
class TestProfileGY33(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=json.loads(gzip.decompress((HERE/'PROFILE_GY33_INVENTORY.json.gz').read_bytes()))
        cls.r=json.loads((HERE/'PROFILE_GY33_SMOKE_RESULTS.json').read_bytes())
    def test_exact_frozen_tree_and_policy(self):
        x=self.x;self.assertEqual(x['tree'],'97ebfab9735203f6cd262035aecb62a1e79f889e')
        self.assertEqual(x['union_module_count'],139);self.assertEqual(len(x['sources']),139)
        self.assertEqual(x['frozen_policy']['bytes'],2776)
        self.assertEqual(x['frozen_policy']['sha256'],'13381e3ff69c98353e409d468889f6c9bee0a25f13d75edd098275b9f513703b')
        for k,v in x['portable_source_pins'].items():self.assertEqual(x['sources'][k]['sha256'],v)
    def test_profiles_no_eager_cycles_or_test_dependencies(self):
        p=self.x['profiles'];self.assertEqual(len(p),31)
        for k,v in p.items():
            self.assertFalse(v['scc_eager'] or v['testlike'] or v['unresolved_imports'],k)
            self.assertEqual(v['module_count'],len(v['modules']))
            self.assertEqual(set(v['modules']),set(v['eager_modules'])|set(v['lazy_only']))
        for k,n in {'fast_visible_observed':10,'observed_conjunctive_direct':8,'observed_factorized_direct':9,'observed_treewidth_direct':10,'observed_order_planner_direct':11,'finite_hypothetical_direct':10,'hypothetical_lifecycle_direct':11,'large_cardinality_byte_limit_direct':24,'frozen_shadow_guard_direct':3,'frozen_filtered_portable_direct':5,'fixture_voi_menu_issuer_direct':4,'typed_voi_advisory_direct':34,'public_dispatch_full':108}.items():self.assertEqual(p[k]['module_count'],n)
        typed=p['typed_voi_advisory_direct']['modules'];self.assertIn('frozen_voi_zero_filter_shadow_portable',typed);self.assertNotIn('frozen_voi_zero_filter_shadow',typed);self.assertNotIn('cognitive_menu',typed)
        self.assertNotIn('typed_voi_advisory',p['public_dispatch_full']['modules'])
    def test_smoke_receipts_exact_no_runtime(self):
        r={v['profile']:v for v in self.r};self.assertEqual(len(r),31);self.assertTrue(all(v['ok'] for v in r.values()))
        self.assertEqual(r['large_cardinality_byte_limit_direct']['receipts'][0][2:], [2573,5731,'a3e63ff648d8a069d25353d73ab10c1dd67579fc7605ea31a68bd6a7ba8dc0de','serialized_view_byte_limit',2573])
        self.assertEqual(r['typed_voi_advisory_direct']['receipts'][-1],['typed_fixture_advisory','qualified_frozen_advisory',2369,14,0,1,55,'no_reveal_or_authority'])
        self.assertTrue(all(x in r['native_readonly_preflight']['receipts'][-2][1] for x in ('missing','refused')))
        for v in r.values():self.assertTrue(set(v['loaded'])<=set(self.x['profiles'][v['profile']]['modules']))
    def test_external_contracts(self):
        x=self.x;self.assertEqual(x['external_hkb_pin'],'8cfbb195f8884e46a73074b7478d3adc4c03ca13')
        self.assertEqual(len(x['external_manifest_blobs']),62)
        abi=x['reviewed_abi_dynamic_targets'];self.assertEqual(len(abi),3);self.assertTrue(all(v['matches'] for v in abi.values()))
        self.assertEqual(len(x['stock_direct_import_source_pins']),4)
if __name__=='__main__':unittest.main()
