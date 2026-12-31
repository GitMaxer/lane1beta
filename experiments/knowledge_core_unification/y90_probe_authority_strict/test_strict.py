"""Detached regression reproduces donor weaknesses; original donor unchanged."""
import unittest,dataclasses,threading,asyncio
import numpy as np
from test_probe_authority import Writer
from probe_authority import ProbeAuthorityBank as Original,digest
from probe_authority_strict import ProbeAuthorityBank as Strict
class T(unittest.TestCase):
    def setUp(self):
        self.w=Writer();self.sid='train-a';x=np.ones(516,np.float64)
        self.p={self.sid:dict(x=x,target=3,row=0,feature_sha=digest(x),kind='actual_current_training_probe')}
    def test_original_sub_float32_mutation_reproduced(self):
        b=Original(self.w,self.p);x=b.probes[self.sid]['x'];x.setflags(write=True);x[0]=1+1e-10
        self.assertNotEqual(x[0],1.);self.assertEqual(digest(x),self.p[self.sid]['feature_sha']);self.assertEqual(len(b.check()),1)
    def test_original_mutable_target_reproduced(self):
        b=Original(self.w,self.p);b.probes[self.sid]['target']=4;self.assertEqual(len(b.check(self.sid,4)),1)
    def test_exact_immutable_strict(self):
        b=Strict(self.w,self.p);p=b.probes[self.sid];x=p.x
        self.assertTrue(np.array_equal(x,self.p[self.sid]['x']));self.assertEqual(len(b.check(self.sid,3)),1)
        with self.assertRaises(ValueError):x.setflags(write=True)
        with self.assertRaises(TypeError):b.probes[self.sid]=None
        with self.assertRaises(dataclasses.FrozenInstanceError):p.target=4
        with self.assertRaises(AttributeError):b.probes={}
        self.p[self.sid]['x'][0]=9;self.p[self.sid]['target']=4
        self.assertEqual(p.x[0],1);self.assertEqual(len(b.check(self.sid,3)),1)
        with self.assertRaises(RuntimeError):b.check(self.sid,4)
    def test_noncanonical_rejected_and_signed_zero_preserved(self):
        self.p[self.sid]['x'][0]=1+1e-10
        with self.assertRaises(RuntimeError):Strict(self.w,self.p)
        x=np.ones(516,np.float32);x[0]=-0.;self.p[self.sid].update(x=x,feature_sha=digest(x))
        b=Strict(self.w,self.p);self.assertTrue(np.signbit(b.probes[self.sid].x[0]))
    def test_epoch_revoke_row_and_close(self):
        for k in ('fact','row','epoch','close'):
            w=Writer();b=Strict(w,self.p)
            if k=='fact':w.fact_registry.live=False
            elif k=='row':w.rows[0].receipt=type('R',(),{'source_id':self.sid})()
            elif k=='epoch':w.fact_registry.sources.epoch+=1
            else:b.close()
            with self.assertRaises(RuntimeError):b.check()
    def test_foreign_thread_task(self):
        b=Strict(self.w,self.p);a=[]
        def attempt():
            try:b.check()
            except RuntimeError:a.append(True)
        t=threading.Thread(target=attempt);t.start();t.join()
        async def misuse():attempt()
        asyncio.run(misuse());self.assertEqual(a,[True,True]);self.assertEqual(len(b.check()),1)
    def test_epoch_change_during_check(self):
        b=Strict(self.w,self.p);old=self.w.current_fact
        def drift(s,p):self.w.registry.epoch+=1;return old(s,p)
        self.w.current_fact=drift
        with self.assertRaises(RuntimeError):b.check()
