import copy,dataclasses
import pytest
from experiments.knowledge_core_unification.yellow.y519.committee import Member,make,from_dict,digest,member
from experiments.knowledge_core_unification.yellow.y491.domain_model import Policy

def m(view='phys',bound=0.25,mean=(0.,),scale=(1.,),weights=(0.,1.)):
 p=Policy(view,mean,scale,weights,1.,None,(1,2),(3,4),(), 'a'*64,8.)
 d=dict(view=view,left_out=5,model=dataclasses.asdict(p),negative_by_owner=((3,1,bound-.25),),bound=bound);return Member(**d,identity=digest(d))
def row(v=1.,safe=True,eligible=True):
 return dict(pre=dict(chem=[],phys=[v],q=[],history=[],safe=safe,pre_refr_any=eligible),union=True,event=True)
def test_bound_uncertainty_and_no_future_feature():
 # phys feature group includes chem (nonempty required)
 a=m(mean=(0.,0.),scale=(1.,1.),weights=(0.,0.,1.));b=m(mean=(0.,0.),scale=(1.,1.),weights=(0.,0.,2.));x=row();x['pre']['chem']=[0.]
 robust=make('loo_phys_robust',[a,b],admitted=True);lo=make('loo_phys_min',[a,b],admitted=True);r=robust.predict(x);q=lo.predict(x);assert r['margin']==q['margin']-.25*r['spread'] and r['accepted']
 y=copy.deepcopy(x);y['event']=False;y['union']=False;assert robust.predict(y)==r
 y['pre']['pre_refr_any']=False;assert not robust.predict(y)['accepted']
 y=copy.deepcopy(x);y['pre']['phys']=[1e6];assert robust.predict(y)['status']=='member_ood_refusal'
 assert not make('loo_phys_robust',[a,b],admitted=False).predict(x)['accepted']
def test_seal_member_tamper():
 a=m(mean=(0.,0.),scale=(1.,1.),weights=(0.,0.,1.));q=make('single_phys_margin',[a],admitted=True);d=dataclasses.asdict(q);assert from_dict(d).identity==q.identity
 z=copy.deepcopy(d);z['members'][0]['bound']=0.
 with pytest.raises(ValueError):from_dict(z)
 z=copy.deepcopy(d);z['penalty']=1.
 with pytest.raises(ValueError):from_dict(z)

def test_portable_committee_seal():
 from hashlib import sha256
 from experiments.knowledge_core_unification.yellow.y519.materialize import materialize
 assert sha256(materialize()).hexdigest()=='4510446fbdeb434ba13123564afe24f73a522ae1248089770af3c6e143bd73b5'
