from types import SimpleNamespace
import numpy as np
import pytest
from audit_chain import anchor_rows,audit_authority
from dual_guard import DualGuard

def fixture():
 p={};c={}
 for i in range(36):
  k=f"train-{i:02}";common=dict(source=k,row=i,target=i,kind="actual_current_training_probe")
  p[k]=(dict(common,feature={"sha256":f"old-{i}"}),np.zeros(516));c[k]=(dict(common,feature={"sha256":f"new-{i}"}),np.ones(516))
 def receipt(bank):
  return [dict(source=k,row=q[0]["row"],feature_sha=q[0]["feature"]["sha256"],kind=q[0]["kind"],fact_digest=f"fact-{k}",fact_epoch=1,fact_source_epoch=2,query_source_epoch=3)for k,q in sorted(bank.items())]
 return p,c,dict(checks=3,records=receipt(c),prior_records=receipt(p))

def test_two_witnesses_math_rows_only_not_new_sources():
 p,c,r=fixture();audit_authority(r,c,p)
 rows=anchor_rows(c,p,"train-01")
 assert len(rows)==70 and len({k for _,k,_ in rows})==35
 assert [(a,k)for a,k,_ in rows[:2]]==[("prior","train-00"),("prior","train-02")]
 g=SimpleNamespace(probes={k:v[0]for k,v in c.items()},old=SimpleNamespace(probes={k:v[0]for k,v in p.items()}))
 assert [(a,k)for a,k,_ in DualGuard._rows(g,"train-01",False)]==[(a,k)for a,k,_ in rows]

def test_reject_fact_mismatch_and_unavailable_observation():
 p,c,r=fixture();r["prior_records"][0]["fact_digest"]="wrong"
 with pytest.raises(RuntimeError):audit_authority(r,c,p)
 p,c,r=fixture();r["prior_records"][0]["feature_sha"]="fabricated"
 with pytest.raises(RuntimeError):audit_authority(r,c,p)
 p,c,r=fixture()
 with pytest.raises(RuntimeError):audit_authority(r,c,None)
