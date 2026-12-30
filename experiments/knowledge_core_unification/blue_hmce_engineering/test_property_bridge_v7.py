import copy,dataclasses,unittest
import numpy as np
from property_bridge_v7 import *
from crossed_v7 import inventory,source
Q=np.random.default_rng(42).normal(size=64).astype(np.float32)
def model(law,variant=0,enabled=True):
    rows,held=law_inventory(law,variant);m=PropertyBridgeV7(PropertyConfig(enabled=enabled))
    for w in (0,1):m.observe_window([s for s in rows if s.window==w],w)
    m.fit()
    return m,rows,held
class TestPropertyV7(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m,cls.rows,cls.held=model('contextual')
    def test_context_positive_and_capacity_control(self):
        r=self.m.summary()['report']
        self.assertEqual(set(r['active']),{c+':'+d for c,d in product(CONTEXTS,DIRECTIONS)})
        self.assertEqual(r['active_map_bytes'],208)
        for k,v in r['pooled_gates'].items():
            if k.startswith('shared:'):self.assertFalse(v['qualified'])
            else:
                self.assertEqual(v['local_fit_rows'],v['matched_fit_rows'])
                self.assertEqual(v['equal_total_bank_coefficients'],v['local_total_context_coefficients'])
                self.assertTrue(all(g>=.08 for g in v['cal_gains'].values()))
        z=self.m.diagnostic([s for s in self.held if s.category=='law_held_interpolation'])
        for r in z.values():self.assertLess(r['errors']['local'],r['errors']['equal_total_blind_bank'])
    def test_global_and_null_refuse_local(self):
        for v in range(3):
            m,_,_=model('global',v);self.assertEqual(set(m.summary()['report']['active']),{'shared:A_to_B','shared:B_to_A'})
            m,_,_=model('linear_null',v);self.assertEqual(m.summary()['report']['active'],[])
    def test_context_law_variants(self):
        for v in (1,2):
            m,_,_=model('contextual',v)
            self.assertEqual(len(m.summary()['report']['active']),4)
    def test_dedup_independent_windows_and_ref_leak(self):
        r=self.m.summary()['report'];self.assertEqual(r['source_count'],512);self.assertEqual(r['unique_measurements'],256)
        self.assertEqual(r['windows'],{0:128,1:128})
        m=PropertyBridgeV7(PropertyConfig(enabled=True))
        m.observe_window([s for s in self.rows if s.window==0],0)
        with self.assertRaises(ValueError):m.fit()
        with self.assertRaises(ValueError):m.observe_window([dataclasses.replace(self.rows[0],source_id='forged',window=1)],1)
        self.assertEqual(set(m._windows),{0})
    def test_sidecar_exact_stock_and_bidirectional_residual(self):
        for mode in ('active','shared','wrong_route','blind_bank','stock'):
            r=self.m.sidecar(self.held[0].raw,Q,mode)
            self.assertEqual(r.vector_bytes,Q.tobytes());self.assertEqual(len(r.participants),2)
            with self.assertRaises(ValueError):r.vector[0]=42
        r=self.m.sidecar(self.held[0].raw,Q)
        for p in r.participants:
            for d,x in p['directions'].items():
                self.assertEqual(x['status'],'qualified_property_residual_sidecar')
                bound=.25*(abs(p['mass_observed']/10-1)if d=='B_to_A'else np.sqrt(2))
                self.assertLessEqual(np.linalg.norm(x['bounded_residual']),bound+1e-10)
        before=r.participants_bytes
        p=r.participants;p[0]['mass_observed']=99
        self.assertEqual(before,r.participants_bytes)
    def test_unknown_ref_unknown_category_out_of_range(self):
        raw=self.rows[0].raw
        for bad in (raw.replace(b'R00',b'R18'),raw.replace(b'metal',b'newkind'),raw.replace(b'mass 2',b'mass 19')):
            r=self.m.sidecar(bad,Q);self.assertEqual(r.vector_bytes,Q.tobytes())
            self.assertTrue(any(x['prediction']is None for p in r.participants for x in p['directions'].values()))
        default=PropertyBridgeV7()
        r=default.sidecar(raw,Q);self.assertTrue(all(x['prediction']is None for p in r.participants for x in p['directions'].values()))
    def test_snapshot_and_report_not_mutable(self):
        s=self.m.snapshot();self.assertTrue(self.m.verify_snapshot(s))
        p=copy.deepcopy(s);p['maps'][next(iter(p['maps']))]['weight']['b64']='forged'
        self.assertFalse(self.m.verify_snapshot(p))
        report=self.m.summary();report['report']['active'].clear()
        self.assertEqual(len(self.m.summary()['report']['active']),4)
    def test_real_v7_independent_property_panel_null(self):
        rows=[s for s in inventory('mass')if s.split in ('fit','cal')]
        m=PropertyBridgeV7(PropertyConfig(enabled=True))
        for w in (0,1):m.observe_window([s for s in rows if s.window==w],w)
        self.assertEqual(m.fit()['report']['active'],[])
if __name__=='__main__':unittest.main()
