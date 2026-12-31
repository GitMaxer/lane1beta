import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.purple_vsa2_gamma_scale_plan_p121.scale_plan import (
    CalibrationWitness,RoleScalePlan,encode,decode,_raster,BINS,D,SLOTS)
from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer

def pin(x):return sha256(str(x).encode()).hexdigest()

class ScalePlanTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(42)
        self.rows=[]
        for i in range(12):
            x=rng.normal(size=(3,64));x/=np.linalg.norm(x,axis=1)[:,None]
            self.rows.append(CalibrationWitness(pin(i),"group-"+str(i),tuple(map(tuple,x))))
        self.plan=RoleScalePlan.fit(self.rows)
        self.x=np.array(self.rows[0].vectors)
    def test_exact_native_parity(self):
        a=encode(self.plan,self.x,pin("held"),expected_plan=self.plan.digest())
        self.assertEqual(a.status,"candidate");self.assertEqual(a.events,192)
        r=np.frombuffer(a.data,dtype=np.uint8).reshape(SLOTS*BINS,D)
        d=decode(self.plan,a.data,expected_plan=self.plan.digest())
        self.assertEqual(d.status,"candidate");self.assertEqual(d.available,(64,64,64))
        for i,s in enumerate(self.plan.scales):
            c=ThetaGammaSpikingPhaseMultiplexer(d_vec=D,n_gamma_slots=1,bins_per_gamma=BINS,value_scale=s)
            name=c.ROLE_SLOT_NAMES[0]
            rr,_=c.encode_roles_into_theta_spike_train({name:torch.tensor(self.x[i])})
            np.testing.assert_array_equal(r[i*BINS:(i+1)*BINS],rr.numpy())
            out=c.decode_roles_from_theta_spike_train(rr)[name]
            np.testing.assert_array_equal(np.array(d.vectors[i],dtype=np.float32),out.numpy())
        self.assertFalse(d.execution_permitted)
    def test_persistence_source_and_cas(self):
        self.assertEqual(RoleScalePlan.restore(self.plan.snapshot()),self.plan)
        self.assertEqual(RoleScalePlan.fit(list(reversed(self.rows))).digest(),self.plan.digest())
        with self.assertRaises(ValueError):RoleScalePlan.fit(self.rows+[self.rows[0]])
        with self.assertRaises(ValueError):RoleScalePlan.fit(self.rows+[replace(self.rows[0],source_sha=pin("new"))])
        with self.assertRaises(ValueError):RoleScalePlan.fit(self.rows[:7])
        with self.assertRaises(ValueError):replace(self.rows[0],origin="inferred")
        with self.assertRaises(ValueError):replace(self.plan,scales=(.1,.2,.3))
        with self.assertRaises(ValueError):RoleScalePlan.restore(self.plan.snapshot().replace(b"gamma-scale.v1",b"gamma-scale.v2"))
        with self.assertRaises(ValueError):encode(self.plan,self.x,pin("held"),expected_plan=pin("foreign"))
        with self.assertRaises(ValueError):decode(self.plan,b"",expected_plan=self.plan.digest())
    def test_refusal_outlier_noise_duplicate(self):
        x=np.zeros((3,64));x[:,0]=1.
        a=encode(self.plan,x,pin("outlier"),expected_plan=self.plan.digest())
        self.assertEqual(a.status,"out_of_support");self.assertEqual(a.clipped,3);self.assertIsNone(a.data)
        a=encode(self.plan,self.x,pin("held"),expected_plan=self.plan.digest())
        r=np.frombuffer(a.data,dtype=np.uint8).reshape(SLOTS,BINS,D).copy()
        dup=r.copy();i=int(np.flatnonzero(dup[0,:,0])[0]);dup[0,(i+1)%BINS,0]=1
        self.assertEqual(decode(self.plan,dup.tobytes(),expected_plan=self.plan.digest()).status,"duplicate_event")
        foreign=r.copy();foreign[4,0,0]=1
        self.assertEqual(decode(self.plan,foreign.tobytes(),expected_plan=self.plan.digest()).status,"invalid_raster")
        loss=r.copy();loss[0,:,:17]=0
        self.assertEqual(decode(self.plan,loss.tobytes(),expected_plan=self.plan.digest()).status,"insufficient_events")
        loss=r.copy();loss[0,:,:6]=0
        d=decode(self.plan,loss.tobytes(),expected_plan=self.plan.digest())
        self.assertEqual(d.status,"candidate");self.assertEqual(d.available,(58,64,64))
        self.assertEqual(tuple(d.vectors[0][:6]),(0.,)*6)
