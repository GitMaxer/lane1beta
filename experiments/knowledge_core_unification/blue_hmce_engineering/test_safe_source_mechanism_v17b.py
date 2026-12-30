import unittest,torch
from test_native_factorial_v17a import T as FixtureT
from run_safe_source_mechanism_v17b import DryObserved,slot_map,prerequisite_receipts,Slot,Reference,sha,canon
from run_native_factorial_v17a import build_panel,source_rows
from ziwago.organism.trainer_handoff import data_sha256

class SafeT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        FixtureT.setUpClass();cls.f=FixtureT('test_actual_donor_stock_observer_exact_native_result')
    def one(self,ref=None):
        l,o=self.f.make_loop();logs=[];source_sha=sha(b'fixture source');slot=Slot(0,source_sha,'fixture-L',0,'ONSET',sha(canon(((),102))))
        def source(lesson,pos,out):return dict(source_sha=source_sha,cue_sha=sha(b'fixture cue'),physical_sha=sha(b'fixture phys'),prefix=[],ticks=[f.tick_id for f in out.zone_event_frames],eventful=bool(l.last_spike_nonzero))
        s=DryObserved(self.f.Observed,l,logs.append,source,lambda k,i:slot,reference=ref)
        with s:
            l.predict(o,l.token_ids)
            with s.teacher(o,102,0,'fixture-L',1.):z=l.learn(o,102,l.token_ids);s.result(z)
        return l,z,s.actual_records[0],slot,s.records[0]
    def test_exact_native_stock_and_no_virtual_write(self):
        a,o=self.f.make_loop();a.predict(o,a.token_ids);r=a.learn(o,102,a.token_ids)
        b,z,rec,slot,d=self.one();self.assertEqual(r,z);self.assertEqual(data_sha256(a.export_state_dict()),data_sha256(b.export_state_dict()))
        self.assertFalse(d['proposal_applied']);self.assertGreater(d['actual_stock_applied'],d['virtual_target']);self.assertEqual(d['stock_prediction']['expected_after'],rec['W_after']);self.assertTrue(d['virtual_v18']['qualified']);self.assertIsNone(rec['v18_match'])
        ref={(slot.lesson,slot.position):Reference(slot,rec['actual_applied'],True,rec['receipt_sha'])}
        c,z2,rec2,slot2,d2=self.one(ref)
        self.assertEqual(data_sha256(b.export_state_dict()),data_sha256(c.export_state_dict()));self.assertEqual(rec,rec2);self.assertEqual(d2['kind'],'same_A_separate_ordinary_reference_no_candidate');self.assertFalse(d2['proposal_applied'])
    def test_actual_frozen_gates(self):
        p=prerequisite_receipts();self.assertFalse(p['active_phase']);self.assertFalse(p['active_factorial'])
    def test_slot_map_source_roles(self):
        p=build_panel(self.f.f.tokenize);_,rows,_=source_rows(p);by={}
        for k in p.Btrain:
            s=p.sources[k];by.setdefault((s.pair,s.role),k)
        keys=tuple(by[k]for k in sorted(by));slots=slot_map(rows,keys,10);self.assertEqual(len(keys),4);self.assertEqual(len(slots),8);self.assertEqual([s.index for s in slots.values()],list(range(8)));self.assertEqual([s.phase for s in slots.values()],['ONSET','STOP']*4)
if __name__=='__main__':unittest.main()
