import hashlib, unittest, torch
from temporal_dose_v18 import *
from ziwago.cortex.spiking_language import _update_projector

class TestSlotDose(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(55); torch.set_num_threads(1)
    def test_exact_native_writer_full_vocab(self):
        w=torch.randn(23,50257,dtype=torch.float32)*.02; read=torch.randn(23); e=torch.randn(50257); gain=.002
        old=w.clone(); a=match_slot(w,read,e,gain,.093)
        self.assertTrue(a['qualified']); self.assertTrue(torch.equal(w,old))
        _,real=_update_projector(w,read*a['scale'],e,gain,optimizer='sgd',weight_decay=0.)
        self.assertEqual(real,a['actual']);self.assertEqual(tensha(w),a['certificate']['expected_after'])
        self.assertEqual(tensha(w-old),a['certificate']['rounded_delta_sha'])
    def test_two_directions_same_dose_distinct_W(self):
        w=torch.randn(19,1009)*.1; r=torch.randn(19); e=torch.randn(1009)
        a=match_slot(w,r,e,.004,.03);b=match_slot(w,r,e.roll(1),.004,.03)
        self.assertTrue(a['qualified'] and b['qualified']);self.assertLessEqual(abs(a['actual']-b['actual']),2e-6)
        self.assertNotEqual(a['certificate']['expected_after'],b['certificate']['expected_after'])
    def test_insufficient_zero_no_amplification(self):
        w=torch.zeros(4,4); r=torch.ones(4); e=torch.ones(4)
        a=match_slot(w,r,e,.001,1.); self.assertFalse(a['qualified']); self.assertLessEqual(a['scale'],1.)
        b=match_slot(w,r,e,1.,0.); self.assertEqual(b['actual'],0.);self.assertEqual(b['scale'],0.)
        c=match_slot(w,r,e*0,1.,1e-8);self.assertFalse(c['qualified'])
    def test_large_weight_rounding_plateau_refused(self):
        w=torch.full((4,4),1e8);r=torch.ones(4);e=torch.ones(4)
        a=match_slot(w,r,e,1.,.1);self.assertFalse(a['qualified']);self.assertEqual(a['actual'],0.)
    def test_reject_bad_inputs(self):
        w=torch.zeros(4,4);r=torch.ones(4);e=torch.ones(4)
        for args in [(w.double(),r,e,1.,.1),(w,r,e,-1.,.1),(w,r,e,1.,float('nan'))]:
            with self.assertRaises(ValueError):match_slot(*args)
        with self.assertRaises(ValueError):match_slot(w,r,e,1.,.1,abs_tol=.001)
    def ref(self):
        s=[Slot(i,'a'*64,'lesson',i,p,'b'*64) for i,p in enumerate(('ONSET','STOP','ONSET'))]
        return s,[Reference(x,1.,True,'c'*64) for x in s]
    def test_no_carry_and_absent_event(self):
        s,ref=self.ref();l=TemporalDoseLedger(ref)
        self.assertEqual(l.offer(s[0]),.65)
        one=l.settle(Actual(s[0],False,0.,0,1,'d'*64,'d'*64,0,'f'*64))
        self.assertFalse(one['slot_qualified']);self.assertEqual(l.offer(s[1]),.65)
        l.settle(Actual(s[1],True,.65,1,2,'d'*64,'e'*64,1,'f'*64));self.assertEqual(l.offer(s[2]),.65)
        with self.assertRaises(ValueError):l.settle(Actual(s[2],True,1.3,2,3,'e'*64,'a'*64,1,'f'*64))
        l.settle(Actual(s[2],True,.65,2,3,'e'*64,'a'*64,1,'f'*64));self.assertFalse(l.summary()['qualified'])
    def test_chain_and_qualified(self):
        s,ref=self.ref();l=TemporalDoseLedger(ref)
        with self.assertRaises(ValueError):l.offer(s[1])
        for i,x in enumerate(s):l.settle(Actual(x,True,.65,2*i,2*i+1,('abc'[i])*64,('bcd'[i])*64,1,'f'*64))
        self.assertTrue(l.summary()['qualified']);self.assertTrue(l.summary()['event_mask_match'])
    def test_prefix_underfill_not_waived(self):
        s=[Slot(i,'a'*64,'lesson',i,'STOP','b'*64) for i in range(3)]
        l=TemporalDoseLedger([Reference(x,.001,True,'c'*64) for x in s]);
        for i,x in enumerate(s):l.settle(Actual(x,True,.0006481,i,i+1,('abc'[i])*64,('bcd'[i])*64,1,'f'*64))
        self.assertTrue(all(x['slot_qualified'] for x in l.summary()['slots'])); self.assertFalse(l.summary()['qualified'])

if __name__=='__main__':unittest.main()
