"""Archived exact GY36 source-only profile contract, no runtime."""
import gzip,json,unittest
from pathlib import Path
HERE=Path(__file__).parent
class TestProfileGY36(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x=json.loads(gzip.decompress((HERE/'PROFILE_GY36_INVENTORY.json.gz').read_bytes()))
        cls.r={z['profile']:z for z in json.loads((HERE/'PROFILE_GY36_SMOKE_RESULTS.json').read_bytes())}
    def test_published_tree(self):
        x=self.x;self.assertEqual(x['tree'],'e4255e003910695d0387a6cc887eade661c8605f')
        self.assertEqual(x['commit'],'35dbbc7390160afbe1b76d5cc96cd303184bd6c1')
        self.assertEqual(x['published_remote']['commit'],'825972e486c8f8c46dba2d5e4ce6f4311184cac9')
        self.assertEqual(x['published_remote']['tree'],x['tree'])
        self.assertEqual(x['union_module_count'],148)
        self.assertEqual(sum(r['bytes'] for r in x['sources'].values()),2198721)
    def test_no_eager_cycles_unresolved_and_fast_scopes(self):
        p=self.x['profiles'];self.assertEqual(len(p),42)
        for k,r in p.items():
            self.assertFalse(r['scc_eager'] or r['unresolved_imports'] or r['testlike'],k)
            self.assertEqual(len(r['modules']),r['module_count'])
        self.assertEqual(p['fast_visible_observed']['module_count'],10)
        head=p['fast_observed_sufficient_head_only'];ladder=p['fast_observed_sufficient_ladder']
        self.assertEqual(head['module_count'],11);self.assertEqual(ladder['module_count'],32)
        self.assertEqual(len(ladder['eager_modules']),10)
        self.assertNotIn('logical_orchestration',head['modules'])
        self.assertIn('logical_orchestration',ladder['modules']);self.assertNotIn('cognitive_menu',ladder['modules'])
        for key,n in {'observed_cutset_direct':11,'observed_distinct_sources_direct':9,'observed_source_capacity_direct':10,'hypothetical_conflicts_direct':11,'hypothetical_joint_prune_direct':12,'regular_goal_overlays_direct':12,'regular_insertion_impact_direct':11,'g94_external_diagnostic_source':2,'public_dispatch_full':115}.items():self.assertEqual(p[key]['module_count'],n)
    def test_all_isolated_receipts(self):
        r=self.r;self.assertEqual(len(r),42);self.assertTrue(all(x['ok'] for x in r.values()))
        for k,v in r.items():self.assertTrue(set(v['loaded'])<=set(self.x['profiles'][k]['modules']))
        f=r['fast_observed_sufficient_ladder']['receipts'];self.assertEqual(f[0][1:3],['observed_sufficient',34]);self.assertEqual(f[1][1:3],['observed_conflict',38]);self.assertEqual(f[2][1],11);self.assertEqual(f[3][1:3],['conditional_derived',274]);self.assertEqual(f[4][1],31)
        self.assertEqual(r['observed_cutset_direct']['receipts'][-1][2:],[16,3698,2,1])
        self.assertEqual(r['observed_source_capacity_direct']['receipts'][0][2:],[2,1,257,3,0,270])
        self.assertEqual(r['regular_goal_overlays_direct']['receipts'][0][2:],[8,3,1154])
        self.assertEqual(r['regular_insertion_impact_direct']['receipts'][0][2:],[266,1,0])
    def test_separate_native_and_external_profiles(self):
        x=self.x;self.assertEqual(len(x['reviewed_abi_dynamic_targets']),3);self.assertTrue(all(v['matches'] for v in x['reviewed_abi_dynamic_targets'].values()))
        g=x['external_g105_separate_profile'];self.assertEqual(g['source_count'],73);self.assertEqual(g['source_bytes'],558776)
        self.assertEqual(g['independent_results_sha256'],'b3e9533a69706873ac90b9251f48317a6b328f0fc043869f647d980269f65a76')
        self.assertEqual(x['external_hkb_pin'],'8cfbb195f8884e46a73074b7478d3adc4c03ca13')
        self.assertTrue(all(not k.startswith('goa_orange') for k in x['sources']))
if __name__=='__main__':unittest.main()
