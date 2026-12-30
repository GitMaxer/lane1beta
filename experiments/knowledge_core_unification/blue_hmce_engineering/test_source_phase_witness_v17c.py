import unittest,base64,dataclasses
import numpy as np
from source_phase_witness_v17c import *
from test_native_factorial_v17a import T as FixtureT
from source_phase_factorial_v17 import build_panel

class WitnessT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FixtureT.setUpClass();cls.panel=build_panel(FixtureT.f.tokenize);cls.owner=sha(b'owner')
    def raw(self):
        raw={};p=self.panel
        for n,k in enumerate(p.groups['A_train']):
            target=p.targets[k].tokens;ranks=[];events=[]
            for i in (0,1):
                b=np.array([n,i,1.],dtype='<f4').tobytes();prefix=list(target[:i]);ranks.append(dict(position=i,prefix=prefix,eventful=True,feature_sha256=sha(b)));events.append(dict(stage='decoder_component',pos=i,prefix=prefix,read=dict(b64=base64.b64encode(b).decode())))
            raw[k]=dict(source_instance_sha=k,exact=True,owner=dict(raw_owner=self.owner),actual=dict(learned_eos=True,eventless_decisions=0),ranks=ranks,events=events)
        return raw
    def guard(self,raw):
        return from_native_A(self.panel,raw,owner_sha=self.owner,basis_sha=sha(b'basis'),margin_reserve_sha=sha(b'margin'),feature_hash=lambda a:sha(a.tobytes()))
    def test_exact_32_actual_shaped_rows(self):
        guard,x=self.guard(self.raw());self.assertEqual(x.shape,(32,3));self.assertEqual(len(set(z.source_instance_sha for z in guard.rows)),16);self.assertEqual(len(set(z.verify(self.panel)for z in guard.rows)),32);self.assertEqual(guard.verify(self.panel),H(dataclasses.asdict(guard)))
    def test_missing_stop_foreign_prefix_or_guard_source(self):
        for kind in ('stop','prefix','owner','read'):
            raw=self.raw();k=self.panel.groups['A_train'][0]
            if kind=='stop':raw[k]['ranks'].pop()
            elif kind=='prefix':raw[k]['ranks'][1]['prefix']=[50256]
            elif kind=='owner':raw[k]['owner']['raw_owner']=sha(b'foreign')
            else:raw[k]['events'][1]['read']['b64']=raw[k]['events'][0]['read']['b64']
            with self.assertRaises((ValueError,RuntimeError)):self.guard(raw)
        g,_=self.guard(self.raw())
        with self.assertRaises((ValueError,RuntimeError)):dataclasses.replace(g,rows=g.rows[:-1]+(g.rows[0],)).verify(self.panel)
    def tick(self,n,ticks,eventful=True):
        return TickSlot(sha(b'source'),'L',n,'ONSET'if n==0 else'STOP',ticks,eventful,.5 if eventful else 0.,sha(str(n).encode()))
    def test_equal_envelope_not_equal_physical_time(self):
        a=(self.tick(0,(11,12)),self.tick(1,(13,14,15,16)));b=(self.tick(0,(11,12,13)),self.tick(1,(14,15,16)))
        v=compare_tick_path(a,b,reference_initial_tick=10,comparison_initial_tick=10);self.assertEqual(v['reference_envelope'],v['comparison_envelope']);self.assertFalse(v['physical_time_equivalence']);self.assertFalse(v['dose_equivalence_claim'])
        self.assertTrue(compare_tick_path(a,a,reference_initial_tick=10,comparison_initial_tick=10)['physical_time_equivalence'])
        c=(dataclasses.replace(a[0],ticks=(21,22)),dataclasses.replace(a[1],ticks=(23,24,25,26)));v=compare_tick_path(a,c,reference_initial_tick=10,comparison_initial_tick=20);self.assertTrue(v['tick_offset_path_exact']);self.assertFalse(v['physical_time_equivalence'])
    def test_eventful_and_invalid_overlap(self):
        a=(self.tick(0,(11,12)),self.tick(1,(13,14)));b=(a[0],self.tick(1,(13,14),False))
        v=compare_tick_path(a,b,reference_initial_tick=10,comparison_initial_tick=10);self.assertTrue(v['absolute_tick_path_exact']);self.assertFalse(v['physical_time_equivalence'])
        with self.assertRaises((ValueError,RuntimeError)):compare_tick_path(a,(a[0],self.tick(1,(12,13))),reference_initial_tick=10,comparison_initial_tick=10)
        with self.assertRaises((ValueError,RuntimeError)):compare_tick_path(a,(a[0],self.tick(1,(13,15))),reference_initial_tick=10,comparison_initial_tick=10)
if __name__=='__main__':unittest.main()
