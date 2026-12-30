"""Synthetic owner/permit mechanics only. No actual acquired source authority."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import margin_guard as mg
from native_pareto_guard import Guard
from projector_guard import sha
from recovery import Chronology
from tracker import exact_norms
from ziwago.cortex.spiking_language import _update_projector

class SyntheticPermit:
 def check(self,sid,target):return [dict(source=sid,target=target,fixture_only=True)]
def test_original_stop_and_stale_refusal():
 # Full native shape and original actual FP32 local update, but only
 # synthetic owner/query/permit stubs. Not a real native source receipt.
 torch.set_num_threads(1)
 g=object.__new__(Guard);events=[];mg.Guard.__init__(g,"protect",events.append)
 g.phase=2;g.prior=SyntheticPermit()
 q=np.zeros(516,np.float64);q[0]=1.
 g.probes={f"s{i:02}":dict(row=i,target=1,feature_sha="fixture",x=q.copy())for i in range(36)}
 g.keys=sorted(g.probes);g.history=Chronology(g.keys);g.wn=None;g.expected_sha=None;g.expected_stamp=None
 W=torch.zeros((516,50257),dtype=torch.float32);scope=SimpleNamespace(active=True,current=None);loop=SimpleNamespace(w_projector=W,token_to_col={1:1,50256:50256})
 g.attach(scope,loop,_update_projector);x=torch.from_numpy(q.astype(np.float32))
 def one(source,role,target):
  scope.current=dict(lesson_id=f"wave7-0-{source}",role=role,target=target,w_before=sha(W),ticks=(1,2))
  e=-torch.softmax(x@W,0);e[target]+=1.
  return g(W,x,e,.01,optimizer="sgd",weight_decay=0.)
 one("s00","ONSET",1);one("s00","STOP",50256);one("s01","ONSET",1)
 tr=[v for v in events if v["stage"]=="norm_tracker"]
 assert len(tr)==3 and [v["role"]for v in tr]==["ONSET","STOP","ONSET"] and tr[-1]["weight_after"]==sha(W)
 assert all(tr[i]["weight_before"]==tr[i-1]["weight_after"]for i in (1,2)) and np.all(exact_norms(W.numpy())<=g.wn)
 assert g.original is _update_projector and len([v for v in events if v["stage"]=="projector_chain"])==1
 W[0,1]+=1e-4;before=sha(W)
 with pytest.raises(RuntimeError,match="revision discontinuity"):one("s02","ONSET",1)
 assert sha(W)==before and len([v for v in events if v["stage"]=="norm_tracker"])==3

def test_independent_numeric_formula():
 from audit_chain import independent_envelope,independent_terms
 from prewrite import envelope
 from tracker import advance
 rng=np.random.default_rng(4137);Q=rng.normal(size=(5,16));S=rng.normal(size=(5,13));y=np.arange(5);z=rng.normal(size=16).astype(np.float32);e=rng.normal(size=13).astype(np.float32);wn=np.ones(13);g=.013
 q=independent_envelope(wn,S,Q,y,z,e,g);r=envelope(S,Q,y,e,g,z,wn)
 assert all(np.array_equal(a,b) for a,b in zip(q,r))
 u,w=independent_terms(wn,z,e,g);assert np.array_equal(np.nextafter((wn+u+w)*(1.+16*np.finfo(np.float64).eps),np.inf),advance(wn,z,e,g))
