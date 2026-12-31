import numpy as np,pytest
from dataclasses import replace
from hashlib import sha256
from .plan import *
from experiments.knowledge_core_unification.purple_vsa2_source_span_plan_p266.plan import make_plan
P='a'*64;O='b'*64;C='c'*64;R='d'*64
split=lambda x:list(x);encode=lambda x:[ord(x)]
def test_partial_status_and_guard():
 t='A B';ids=[ord(x)for x in ' '+t];src=make_plan(t,P,split,encode,ids)
 D=np.zeros((4,2));D[0,0]=.145;D[1,1]=.15;T=np.zeros((64,2));T[0]=[1,-1];v=np.zeros(64);v[0]=1
 access=compile_access(owner_sha=O,source_operator_sha=P,receiver_calibration_sha=C,runtime_sha=R,theta=T,mean=np.zeros(64),drive=D,cells=(73,92),offsets=[.18,.03])
 e=Evidence(src.input_digest,src.digest,O,'plain',('observed_in_scope','conflict'),((1,),(3,)))
 kw=dict(expected_access=access.sha,expected_source=src.input_digest,expected_evidence=e.sha,expected_evidence_owner=O,expected_receiver_owner=O,expected_operator=P,expected_runtime=R,expected_calibration=C,expected_scope='plain',expected_vector=view_hash(v),tokenizer_pin=P,text=t,ids=ids,split=split,encode=encode)
 r=apply(access,src,e,v,**kw);assert r['gains']==[.145,0.,0.,0.] and r['offsets']==[.18,0.] and r['qualified']==(True,False) and not r['fact_authority']
 for changes in [{'expected_access':P},{'expected_source':P},{'expected_evidence':P},{'expected_evidence_owner':P},{'expected_receiver_owner':P},{'expected_operator':R},{'expected_runtime':O},{'expected_calibration':P},{'expected_scope':'reported'},{'expected_vector':P},{'text':'C B'}]:
  with pytest.raises(ValueError):apply(access,src,e,v,**(kw|changes))
 with pytest.raises(ValueError):apply(replace(access,drive=bytes(32)),src,e,v,**kw)
 with pytest.raises(ValueError):apply(access,src,replace(e,statuses=('observed_in_scope','observed_in_scope')),v,**kw)
 with pytest.raises(ValueError):apply(access,src,e,v+1,**kw)
 e2=replace(e,spans=((),(3,)))
 with pytest.raises(ValueError):apply(access,src,e2,v,**(kw|{'expected_evidence':e2.sha}))
 e3=replace(e,spans=((1,),(1,)))
 with pytest.raises(ValueError):apply(access,src,e3,v,**(kw|{'expected_evidence':e3.sha}))

 # An independently revised M evidence generation reuses unchanged Theta/receiver access.
 e4=replace(e,owner_sha=C,statuses=('observed_in_scope','observed_in_scope'))
 r2=apply(access,src,e4,v,**(kw|{'expected_evidence':e4.sha,'expected_evidence_owner':C}))
 assert r2['gains']==[.145,-.15,0.,0.] and r2['offsets']==[.18,.03]
 with pytest.raises(ValueError):apply(access,src,e,v,**(kw|{'expected_evidence_owner':C}))

def test_exhaustive_status_pairs_and_cross_coupled_actuator():
 t='A B';ids=[ord(x)for x in ' '+t];src=make_plan(t,P,split,encode,ids)
 D=np.array([[.09,.05],[.06,-.10],[.02,.04],[.03,.04]]);T=np.zeros((64,2));T[0]=[1,-1];v=np.zeros(64);v[0]=1
 access=compile_access(owner_sha=O,source_operator_sha=P,receiver_calibration_sha=C,runtime_sha=R,theta=T,mean=np.zeros(64),drive=D,cells=(73,92),offsets=[.18,.03])
 for s0 in STATES:
  for s1 in STATES:
   e=Evidence(src.input_digest,src.digest,C,'plain',(s0,s1),((1,),(3,)))
   kw=dict(expected_access=access.sha,expected_source=src.input_digest,expected_evidence=e.sha,expected_evidence_owner=C,expected_receiver_owner=O,expected_operator=P,expected_runtime=R,expected_calibration=C,expected_scope='plain',expected_vector=view_hash(v),tokenizer_pin=P,text=t,ids=ids,split=split,encode=encode)
   r=apply(access,src,e,v,**kw)
   for i,s in enumerate((s0,s1)):
    if s!='observed_in_scope':assert r['gains'][i]==r['gains'][i+2]==r['offsets'][i]==r['qualified_coordinate'][i]==0
   assert not r['fact_authority'] and not r['execution_permitted'] and max(abs(x)for x in r['gains'])<=.15

def test_invalid_calibration_rejected_before_access():
 D=np.zeros((4,2));T=np.zeros((64,2));kw=dict(owner_sha=O,source_operator_sha=P,receiver_calibration_sha=C,runtime_sha=R,theta=T,mean=np.zeros(64),drive=D,cells=(73,92),offsets=[.18,.03])
 for bad in [{'cells':(1,1)},{'cells':(-1,1)},{'cells':(1,128)},{'cells':(True,2)},{'offsets':[.26,0]},{'theta':np.ones((64,2))*np.nan},{'drive':np.ones((4,2))},{'drive':np.zeros((2,2))}]:
  with pytest.raises(ValueError):compile_access(**(kw|bad))
