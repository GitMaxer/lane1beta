import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.purple_vsa2_source_binding_p103.binding import token_ids,sequence,learn,SpanMemory
from experiments.knowledge_core_unification.purple_vsa2_scope_memory_p109.scope_memory import Memory,Theta,Witness
from experiments.knowledge_core_unification.purple_vsa2_scope_role_p108.run import Names,features
from experiments.knowledge_core_unification.purple_vsa2_scope_frame_p110.source_frame import RoleProgram,read
class PurpleBoundaryTests(unittest.TestCase):
    def test_exact_tokens_every_public_candidate_path(self):
        x=(11,1,70,80,3,99,51);y=(11,3,70,80,1,99,51);schema=learn([(x,y)])
        m=Memory(Theta(256,123,("fiction","reported"))).acquire(Witness("a","g1",(1,2,9),(1,2,6,7,9),"fiction")).acquire(Witness("b","g2",(3,4,9),(3,4,6,7,9),"fiction"))
        q=(20,21,6,7,9)
        self.assertEqual(m.read(q,joint=True).candidate,"fiction")
        names=Names((((1,),"a"),((2,),"b")))
        spans=((0,1,"a"),(3,4,"b"))
        for bad in ((True,), (12.875,), (50257,), (-1,), (1,)*513, iter([1,2])):
            with self.assertRaises(ValueError):sequence(bad,64,123)
            with self.assertRaises(ValueError):schema.parse(bad)
        for bad in ((20,21,6.,7.,9.),(20,21,6,7,True)):
            with self.assertRaises(ValueError):m.read(bad,joint=True)
            with self.assertRaises(ValueError):names.read(bad)
        with self.assertRaises(ValueError):features((1,9.,8,2),spans,64,7,"hv")
        with self.assertRaises(ValueError):SpanMemory([])  # mutable direct constructor
        with self.assertRaises(ValueError):replace(schema,span_lengths=(True,))
        with self.assertRaises(ValueError):sequence((1,),True,123)
        with self.assertRaises(ValueError):sequence((1,),64,True)
        with self.assertRaises(ValueError):learn([(x,y)]*129)
    def test_scope_exact_cas_and_immutable_owner(self):
        t=Theta(256,123,("fiction","reported"));a=Witness("a","g1",(1,2,9),(1,2,6,7,9),"fiction");b=Witness("b","g2",(3,4,9),(3,4,6,7,9),"fiction")
        m=Memory(t).acquire(a).acquire(b);old=m.digest
        for bad in (False,0.,np.int64(0)):
            with self.assertRaises(ValueError):m.acquire(replace(a,revision=1),expected_prior=bad)
        self.assertEqual(m.digest,old)
        m1=m.acquire(replace(a,revision=1),expected_prior=0)
        for bad in (True,1.,np.int64(1)):
            with self.assertRaises(ValueError):m1.acquire(replace(a,revision=2),expected_prior=bad)
            with self.assertRaises(ValueError):m1.revoke("a",bad)
        with self.assertRaises(ValueError):m.read((20,21,6,7,9),min_margin=float('nan'))
        with self.assertRaises(ValueError):m.read((20,21,6,7,9),joint=1)
        with self.assertRaises(ValueError):replace(m,active=list(m.active))
        with self.assertRaises(ValueError):replace(m,active=m.active+(replace(a,source="other"),))
        self.assertEqual(m1.revoke("a",1).read((20,21,6,7,9),joint=True).status,"insufficient")
    def test_role_fit_and_frozen_numeric_state(self):
        x=np.eye(64,dtype=float)[:3];y=np.array([0,1,2]);params=dict(alpha=.1,confidence=0.,margin=0.,novelty=-1.)
        role=RoleProgram.fit(x,y,64,7,"hv",params)
        for kwargs in (dict(x=x.astype(complex)),dict(y=y.astype(float)),dict(y=np.array([False,True,False])),dict(y=np.array([0,1,3])),dict(x=np.full_like(x,np.nan)),dict(params=params|{"margin":float("nan")}),dict(params=params|{"alpha":0.}),dict(width=True)):
            args=dict(x=x,y=y,width=64,seed=7,kind='hv',params=params);args.update(kwargs)
            with self.assertRaises(ValueError):RoleProgram.fit(**args)
        with self.assertRaises(ValueError):replace(role,weights=bytes(1))
        with self.assertRaises(ValueError):replace(role,weights=np.full(192,np.nan,dtype='<f8').tobytes())
        with self.assertRaises(ValueError):replace(role,n_positive=True)
        with self.assertRaises(ValueError):read((1.,2,3),role,Names(),Memory(Theta(256,7,("fiction",))))
        self.assertIsInstance(role.digest,str)
