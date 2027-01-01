import dataclasses,numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y480.reduce import reduce,verify

def go(X,y,W=None,**kw):
 X=np.array(X,dtype='f4');y=np.array(y);W=np.zeros((X.shape[1],5),dtype='f4') if W is None else W;l=tuple(f'row{i}' for i in range(len(X)));r=reduce(W,X,y,lineage=l,cap=1,**kw);assert verify(W,X,y,r,lineage=l,cap=1);return r

def test_exact_convex_and_lineage():
 r=go([[1,0],[0,1],[.5,.5],[1,0],[.5,.5]],[1,1,1,1,2]);assert len(r.kept)==3;assert {c.kind for c in r.certificates}=={'exact_duplicate','exact_convex'};assert len(r.lineage)==5;assert r.approximate_loss==0

def test_rank_is_not_hull_and_target_disjoint():
 r=go([[1,0],[2,0],[1,0],[-1,0]],[1,2,2,1]);assert len(r.kept)==4

def test_approx_bound_and_fail_closed():
 X=np.array([[1,0],[1,2**-23]],dtype='f4');W=np.zeros((2,5),dtype='f4');r=go(X,[1,1],W,max_approx_loss=1e-6);assert len(r.kept)==1 and r.certificates[0].kind=='bounded_approx';assert r.approximate_loss >= np.sqrt(2)*2**-23
 W[1,4]=100.
 with pytest.raises(ValueError):verify(W,X,[1,1],r,lineage=r.lineage,cap=1)
 r2=go(X,[1,1],W,max_approx_loss=1e-6);assert len(r2.kept)==2 # unobserved far competitor forces conservative no-drop

def test_tampering_and_source_identity():
 X=np.array([[1,0],[1,0]],dtype='f4');W=np.zeros((2,5),dtype='f4');y=[1,1];r=go(X,y,W);l=r.lineage
 with pytest.raises(ValueError):verify(W,X,[1,2],r,lineage=l,cap=1)
 with pytest.raises(ValueError):verify(W,X,y,r,lineage=l[::-1],cap=1)
 with pytest.raises(ValueError):verify(W,X,y,r,lineage=l,cap=2)
 c=dataclasses.replace(r.certificates[0],weights=((1,2),));bad=dataclasses.replace(r,certificates=(c,))
 with pytest.raises(ValueError):verify(W,X,y,bad,lineage=l,cap=1)

def test_exact_fractional_not_dyadic_weight():
 r=go([[0,1],[3,1],[1,1]],[1,1,1]);assert len(r.kept)==2 and r.certificates[0].kind=='exact_convex';assert set(r.certificates[0].weights)=={(1,3),(2,3)}

def test_invalid_panel():
 with pytest.raises(ValueError):reduce(np.eye(2),np.eye(2),[0,1],lineage=('a','a'),cap=1)
 with pytest.raises(ValueError):reduce(np.eye(2),np.eye(2),[0,1],lineage=('a','b'),cap=1,qualified=False)


def test_fast_duplicates_and_signed_zero():
 X=np.array([[1.,-0.],[1.,0.],[.5,.5]],dtype='f4');W=np.zeros((2,5),dtype='f4');r=go(X,[1,1,1],W,mode='duplicates');assert r.kept==(0,2) and r.row_sha[0]!=r.row_sha[1];assert r.certificates[0].support==(0,)
 assert verify(W+1,X,[1,1,1],r,lineage=r.lineage,cap=1) # exact geometry universal in W

def test_approx_full_materialized_margin():
 from experiments.knowledge_core_unification.yellow.y477.local_margin import solve
 X=np.array([[1.,0.],[1.,2**-23],[0.,1.]],dtype='f4');W=np.zeros((2,5),dtype='f4');y=np.array([1,1,2]);r=reduce(W,X,y,lineage=('a','b','c'),cap=1,max_approx_loss=1e-6);assert len(r.kept)==2 and r.approximate_loss>0
 idx=list(r.kept);s=solve(W,X[idx],y[idx],cap=1,qualified=True,guard=r.guard);assert s.status=='fit_only_candidate';D=W.copy();D[:,list(s.columns)]=s.candidate;score=X@D;own=score[np.arange(len(y)),y].copy();score[np.arange(len(y)),y]=-np.inf;assert min(own-score.max(1))>=.02

def test_verified_actual_constraint_reduction_summary():
 import json
 from pathlib import Path
 p=Path(__file__).parent;a=json.loads((p/'actual.json').read_text());assert len(a)==24 and all(x['full_original_margin_pass'] and x['same_candidate_sha'] for x in a)
 r=[x for x in a if x['mode']=='exact' and x['panel']=='earned'];assert sum(x['rows'] for x in r)==194 and sum(x['remaining'] for x in r)==132
