"""Exact RFC27 source operations on deterministic synthetic fixture tapes only."""
import unittest
import hashlib
from unittest.mock import patch
import numpy as np
from transport import *
from transport_query_all import query_all,query_all_reference
from experiment27 import evaluate
from morphogenesis import DKEY,Trace

def fixture(seed):
    q=np.ones(W)
    role=np.stack([np.roll(np.arange(1,W+1,dtype=float),1),np.roll(np.arange(1,W+1,dtype=float),3)])
    src=Source(SOURCE_ID,0,SCENE,(27,3,9,2),(3,2),hashlib.sha256(SCENE.encode()).hexdigest(),q,role,np.arange(1,W+1,dtype=float))
    rng=np.random.default_rng(seed*31+src.tokens[0]);baseline=rng.uniform(.44,.56,(T,W));baseline[:4]+=.04;baseline[4:]=.50
    # Deliberately nontrivial deterministic synthetic response field; *not*
    # a native physical result. Same input/trace shapes as actual RFC27.
    g=np.random.default_rng(seed+991);matrix=g.normal(0,.15,(D,T,128));quadratic=g.normal(0,.1,(D,T,128))
    def prepare(s):
        f,h=factors(s)
        return {"state":s,"root":pin(["root",seed]),"witness":src.witness,"start":0,"masked_sha":pin(["masked",seed]),
                "anchor":pin([seed,s]),"atp":[f]*Z,"ado":[h]*Z}
    def run(s,k,a):
        ls={k:np.zeros((T,w)) for k,w in SHAPES.items()}
        ls["input"]=(baseline+a).astype(np.float32).astype(float);f,h=factors(s)
        ls["zone_atp"][:]=f;ls["zone_ado"][:]=h
        ls["source"][:]=np.arange(128)[None,:]%Z;ls["mesh"][:]=.8
        u=a[P-1,:D];linear=(u@matrix.reshape(D,-1)).reshape(T,128)
        nonlinear=((u*u)@quadratic.reshape(D,-1)).reshape(T,128)
        ls["mesh"][P-1:]+=((f+h)*linear+(1+h)*nonlinear)[P-1:]
        if u[0]>.05 and h>0:ls["source"][P-1:,:8]=1
        c=prepare(s);t=Trace(seed,c["root"],c["anchor"],src.witness,c["anchor"],pin([s,a.tolist()]),tuple(range(1,T+1)),a,tuple(ls.items()))
        return ThresholdTape(t,np.zeros((T,Z,len(DKEY))))
    return src,prepare,run

def model(seed=DEV[0],state="mid"):
    src,prepare,run=fixture(seed);actions=action_rows();corners=[];nodes={}
    for s in CORNERS:
        z=run(s,"off",np.zeros((T,W)));nodes[s]={k:run(s,k,a)for k,a in actions.items()}
        corners.append(Corner(z,nodes[s]))
    z=run(state,"off",np.zeros((T,W)))
    tt={k:run(state,k,actions[k])for k in SPARSE}
    U=np.stack([node_u(tt[k],P)for k in SPARSE])
    Y=np.stack([effect(z.trace,tt[k].trace)for k in SPARSE])
    E=np.array([[event_distance(tt[k],nodes[s][k],P)for s in CORNERS]for k in SPARSE])
    return Transport(STATES[state],corners,U,Y,E)

def bits(a,b):
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()

def state_digest(m):
    arrays=[m.U,m.bary,m.event]
    for c in m.corners:arrays.extend([c.linear.C,c.residual.U,c.residual.coef])
    for r in (m.local,m.uniform,m.soft):arrays.extend([r.U,r.coef])
    return [hashlib.sha256(x.tobytes()).hexdigest()for x in arrays]

class QueryAllTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=model();cls.cat=catalogue()
    def test_exact_and_unchanged(self):
        for seed in DEV+HOLD[:2]:
            for state in INTERIOR:
                m=model(seed,state);before=state_digest(m)
                for U in (np.zeros((1,D)),np.stack([a[P-1,:D] for a in validation_actions(P)]),self.cat):
                    a=query_all_reference(m,U);b=query_all(m,U)
                    self.assertEqual(list(a),list(b))
                    self.assertTrue(all(bits(a[k],b[k])for k in MODES))
                    self.assertEqual(before,state_digest(m))
    def test_independent_results(self):
        a=query_all(self.m,self.cat);before=state_digest(self.m)
        orig={k:hashlib.sha256(v.tobytes()).hexdigest()for k,v in a.items()}
        a["bilinear"].fill(0)
        self.assertEqual(before,state_digest(self.m))
        self.assertTrue(all(hashlib.sha256(a[k].tobytes()).hexdigest()==orig[k]for k in MODES if k!="bilinear"))
        b=query_all(self.m,self.cat)
        self.assertEqual(hashlib.sha256(b["bilinear"].tobytes()).hexdigest(),orig["bilinear"])
    def test_catalogue_plan(self):
        U=self.cat
        a=query_all_reference(self.m,U);b=query_all(self.m,U)
        for mode in MODES:
            for i in (0,len(U)//2,len(U)-1):
                target=a[mode][i].copy()
                valid=[{"qualified":True,"u":U[i].tolist()}]
                self.assertEqual(plan(U,a[mode],target,valid,rms(target)),plan(U,b[mode],target,valid,rms(target)))
    def test_invalid_queries(self):
        for U in (np.zeros((1,3)),np.ones((1,D)),np.array([[np.nan,0,0,0]])):
            with self.assertRaises(ValueError):query_all(self.m,U)
    def test_large_fallback(self):
        U=np.tile(self.cat[0],(385,1))
        a=query_all_reference(self.m,U);b=query_all(self.m,U)
        self.assertTrue(all(bits(a[k],b[k])for k in MODES))
    def test_custom_map_fallback(self):
        class Map:
            def __init__(self):self.calls=[]
            def query(self,U,m):self.calls.append(m);return U.copy()
        o=Map();a=query_all(o,np.zeros((1,D)))
        self.assertEqual(o.calls,list(MODES));self.assertEqual(list(a),list(MODES))
    def test_call_count(self):
        U=self.cat[:2];calls=[];original=Corner.query
        def observed(c,U):calls.append(id(c));return original(c,U)
        with patch.object(Corner,"query",observed):
            query_all_reference(self.m,U);self.assertEqual(len(calls),13)
            calls.clear();query_all(self.m,U);self.assertEqual(len(calls),4)
    def test_noop_full_evaluate(self):
        seed=DEV[0];src,prepare,run=fixture(seed)
        # Exact donor evaluate source supplied by qualification harness. Two
        # variants replace only repeated query comprehensions with query_all.
        from experiment27_batch_qualification import evaluate as batched
        a,ar=evaluate(seed,src,prepare,run);b,br=batched(seed,src,prepare,run)
        self.assertEqual(a,b)
        self.assertEqual({s:{k:t.record()for k,t in v.items()}for s,v in ar.items()},
                         {s:{k:t.record()for k,t in v.items()}for s,v in br.items()})
