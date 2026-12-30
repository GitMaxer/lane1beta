import unittest,types,dataclasses
from run_acquired_stock_v17d import *
from test_safe_source_mechanism_v17b import SafeT as FixtureT
class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FixtureT.setUpClass();cls.f=FixtureT('test_exact_native_stock_and_no_virtual_write')
    def test_fixed_96_and_passive_drain(self):
        p=build_panel(self.f.f.f.tokenize);A=sum((fixed_A(p,w)for w in (1,2,3)),());self.assertEqual(len(A),96);self.assertEqual(len(set(A)),16)
        events=[];logs=[];bare=DrainedBare(events,logs.append,1)
        for i in range(64):
            events.extend(dict(stage='fixture',idx=i,x=j)for j in range(22))
            with bare.teacher(None,20,i%2,'lesson',1.):bare.result(dict(loss_status='scored',readout_applied_delta_norm=1.))
        self.assertEqual(len(bare.rows),64);self.assertEqual(sum(len(x['events'])for x in logs),64*22);self.assertEqual(len(events),0)
    def test_native_stock_reference_repeated_virtual_only(self):
        f=self.f;a,z,raw,s,vr=f.one();slots={(s.lesson,s.position):s};owner=types.SimpleNamespace(raw_owner=sha(b'actual-shaped fixture owner'),W=raw['W_before'],tick=raw['ticks'][0]-1)
        ref=freeze_reference((raw,),slots,owner,owner,(s.source_sha,));rr={(s.lesson,s.position):r for r in ref.ref()};b,z2,raw2,s2,v2=f.one(rr)
        result=compare_repeated(ref,ref.digest,(raw2,),slots,owner,owner,(raw,),(v2,));self.assertTrue(result['all_actual_stock_exact']);self.assertTrue(result['tick_path']['physical_time_equivalence']);self.assertFalse(result['actual_W_path_matched_to_virtual_claim']);self.assertTrue(result['virtual'][0]['virtual_qualified']);self.assertGreater(result['virtual'][0]['actual_stock'],result['virtual'][0]['target'])
        with self.assertRaises((ValueError,RuntimeError)):compare_repeated(ref,sha(b'foreign'),(raw2,),slots,owner,owner,(raw,),(v2,))
        bad=dict(raw2,ticks=[x+1 for x in raw2['ticks']]);v=compare_repeated(ref,ref.digest,(bad,),slots,owner,owner,(raw,),(v2,));self.assertFalse(v['all_actual_stock_exact']);self.assertFalse(v['tick_path']['physical_time_equivalence'])
    def test_no_actual_phase_or_overspend_false_claim(self):
        a,z,r,s,v=self.f.one();slots={(s.lesson,s.position):s}
        with self.assertRaises((ValueError,RuntimeError)):exact_stock_rows((dict(r,v18_match={'fake':True}),),slots)
        with self.assertRaises((ValueError,RuntimeError)):exact_stock_rows((dict(r,prefix=[22]),),slots)
if __name__=='__main__':unittest.main()
