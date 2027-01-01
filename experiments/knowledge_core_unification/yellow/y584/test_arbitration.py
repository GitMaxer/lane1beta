"""Detached synthetic arithmetic/policy guards; no real native tick."""
import unittest,copy,random,math
from fractions import Fraction as F
from types import SimpleNamespace
import numpy as np,torch
from experiments.knowledge_core_unification.yellow.y485.online import pack,digest,pair
from .resources import *
from .arbitration import arbitrate,dominance,baseline_key
from .audit import common_prefix
OWNER=digest('owner');ROOT=digest('root');PLAN=digest('plan');SOURCE=digest('source');H=digest('h')
def fake_state(t,*,atp=(.8,)*4,ado=(.1,)*4,global_ado=.1,loads=(.2,)*4,ca=(0.,)*4,applied=(.1,)*4,applied_ca=(0.,)*4,phase='awake',half=.5,gain=.25,mean_ca=None):
 e=torch.tensor(applied,dtype=torch.float64)+gain*(torch.tensor(applied_ca,dtype=torch.float64)/(torch.tensor(applied_ca,dtype=torch.float64)+half))
 return stamp(dict(tick=t,clock=[t]*2,phase=phase,atp=list(atp),ado=list(ado),global_ado=global_ado,zone_load=list(applied),effective_load=e.tolist(),applied_ca=list(applied_ca),previous_load=list(loads),previous_ca_by_zone=list(ca),previous_ca=sum(ca)/4 if mean_ca is None else mean_ca,previous_load_tick=t,calcium_half=half,calcium_gain=gain,local_energy=[None]*4,physical_authority=False))
def scope(ss,t=11):return dict(owner_sha=OWNER,root_sha=ROOT,action_sha=digest(ss),tick=t,n_zones=4,kind='observed_current')
def proof(ss,pre,post,mass=F(1,4),tonic=0,facets=2,coords=4,status='qualified'):
 return stamp(dict(subset=ss,status=status,scope=scope(ss,pre['tick']+1),pre_resource_sha=pre['sha'],plan_sha=PLAN,source_pin=SOURCE,h_sha=H,safe=[True]*4,active=[0,1],cost_branch=pair(mass),cost_tonic=tonic,qualified_count=len(ss) if status=='qualified' else 0,facets=facets if status=='qualified' else 0,coordinates=coords if status=='qualified' else 0,post=post,resource_sha=digest(['resource',ss]),raw_sha=digest(['raw',ss]),physical_authority=False,energy_authority=False))
def arbit(pre,ps):
 specs=[dict(subset=v['subset'],mass=v['cost_branch'] if v['status']=='qualified' else pair(F(1,4))) for v in ps]
 return arbitrate(specs,ps,pre,owner_sha=OWNER,root_sha=ROOT,plan_sha=PLAN,source_pin=SOURCE,h_sha=H,safe=(True,)*4,active=(0,1))
def witness(t=11):
 cfg=dict(baseline_load=.05,spike_reference_per_ms=.02,current_reference=5.)
 rows=[]
 for z,count in [(0,1),(2,2)]:
  rows.append(dict(zone=z,spike_count=float(count),spike_mean=count/128,i_ff=.3,i_fb=.2,i_inh=.1,noise_mean=.05,calcium_mean=.2+z/10,pump_cost=.1,removed=.02))
 v=dict(tick=t,active=[0,2],config=cfg,rows=rows,physical_authority=False)
 r=load_result(v);return stamp(dict(v,native_load=r['load'],native_counts=r['counts'],native_calcium=r['calcium'],native_mean_calcium=r['mean_calcium'],native_load_tick=t))
def actual_resource_fixture():
 pre=fake_state(10,loads=(.1,.2,.3,.4),ca=(.1,.2,.3,.4));w=witness();post=fake_state(11,loads=w['native_load'],ca=w['native_calcium'],applied=pre['previous_load'],applied_ca=pre['previous_ca_by_zone'],mean_ca=w['native_mean_calcium'])
 sp=np.zeros((4,1,128),dtype='f4');sp[0,0,0]=1;sp[2,0,:2]=1
 fr=dict(tick=11,active=[0,2],spikes=pack(sp));sc=scope((0,2));return pre,post,w,sc,fr
class Tests(unittest.TestCase):
 def test_actual_load_delayed_proxy_arithmetic(self):
  pre,post,w,sc,fr=actual_resource_fixture();r=transition(pre,post,w,sc,fr);self.assertTrue(verify_transition(r,pre,sc,fr));self.assertFalse(r['energy_authority'])
  q=w['rows'][0];want=.05+q['spike_mean']/.02+(q['i_ff']+q['i_fb']+q['i_inh']+1.5+q['noise_mean'])/5+.1*.02
  self.assertAlmostEqual(w['native_load'][0],want)
 def test_invalid_load_or_applied_prior_rejected(self):
  pre,post,w,sc,fr=actual_resource_fixture();bad=copy.deepcopy(w);bad['native_load'][0]+=.001;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):transition(pre,post,bad,sc,fr)
  bad=copy.deepcopy(post);bad['zone_load'][0]+=.001;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):transition(pre,bad,w,sc,fr)
  bad=copy.deepcopy(post);bad['previous_load_tick']=10;bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):transition(pre,bad,w,sc,fr)
 def test_legacy_prior_calcium_fallback(self):
  pre,_,w,sc,fr=actual_resource_fixture();pre=fake_state(10,loads=(.1,.2,.3,.4),ca=(0.,)*4,mean_ca=.1);post=fake_state(11,loads=w['native_load'],ca=w['native_calcium'],applied=pre['previous_load'],applied_ca=(.1,)*4,mean_ca=w['native_mean_calcium'])
  self.assertTrue(verify_transition(transition(pre,post,w,sc,fr),pre,sc,fr))
 def test_readonly_native_call_contract_fake(self):
  # Fake owner/cortex only; no Flat initialization or actual native tick.
  cs=[]
  for z in range(4):
   spike=torch.zeros((1,128),dtype=torch.float32);spike[0,:z]=1
   pp=SimpleNamespace(last_i_ff=torch.full_like(spike,.2),last_i_fb=torch.full_like(spike,.1),last_i_inh=torch.zeros_like(spike),noise=torch.full_like(spike,.05),ca=torch.full_like(spike,.1),last_scco_ca_removed=.02)
   cs.append(SimpleNamespace(_last_s=spike,pyr=pp,_mod_ctx={'scco_ca_cost':.1}))
  life=SimpleNamespace(cfg=SimpleNamespace(baseline_load=.05,spike_reference_per_ms=.02,current_reference=5.));core=SimpleNamespace(life=life,chemistry=SimpleNamespace(tick=11),moe_cortex=SimpleNamespace(columns=cs))
  def fake(owner,out):
   ids=out.active_expert_ids;load=[.05]*4;counts=[0.]*4;ca=[0.]*4
   for z in ids:
    c=cs[z];p=c.pyr;counts[z]=float(c._last_s.sum());load[z]+=float(c._last_s.float().mean())/.02+(float(p.last_i_ff.abs().mean())+float(p.last_i_fb.abs().mean())+float(p.last_i_inh.abs().mean())+1.5+float(p.noise.abs().mean()))/5;load[z]+=.1*.02;ca[z]=float(p.ca.mean())
   life.previous_load=torch.tensor(load,dtype=torch.float64);life.previous_ca_by_zone=torch.tensor(ca,dtype=torch.float64);life.previous_ca=sum(ca[z] for z in ids)/len(ids);life.previous_load_tick=11
   return load,counts
  life._observe_cortical_load=fake;sc,rows=install_load_observer(core)
  with sc:r=life._observe_cortical_load(core,SimpleNamespace(active_expert_ids=[1,3]))
  self.assertEqual(len(rows),1);self.assertEqual(verify_load(rows[0])['load'],r[0]);self.assertIs(life._observe_cortical_load,fake)
 def test_equal_dose_strict_dominance(self):
  pre=fake_state(10);a=fake_state(11,loads=(.2,.3,.2,.2));b=fake_state(11,loads=(.2,.2,.2,.2))
  r=arbit(pre,[proof((0,),pre,a),proof((1,),pre,b)]);self.assertEqual(r['baseline'],(0,));self.assertEqual(r['resource'],(1,));self.assertTrue(r['changed']);self.assertEqual(r['exact_dose_ties'],1);self.assertFalse(r['physical_authority'])
 def test_no_resource_compensation_or_progress_loss(self):
  pre=fake_state(10);a=fake_state(11,loads=(.2,.3,.2,.2),ca=(0.,)*4)
  for b,kw in [(fake_state(11,loads=(.2,.2,.2,.2),atp=(.799999999999,.8,.8,.8)),{}),(fake_state(11,loads=(.2,.2,.2,.2),ado=(.1000000000001,.1,.1,.1)),{}),(fake_state(11,loads=(.2,.2,.2,.2),ca=(.001,0.,0.,0.)),{}),(fake_state(11,loads=(.2,.2,.2,.2)),{'facets':1}),(fake_state(11,loads=(.2,.2,.2,.2)),{'coords':3}),(fake_state(11,loads=(.2,.2,.2,.2)),{'mass':F(1,4)+F(1,2**22)}),(fake_state(11,loads=(.2,.2,.2,.2)),{'tonic':1})]:
   r=arbit(pre,[proof((0,),pre,a),proof((1,),pre,b,**kw)]);self.assertFalse(r['changed']);self.assertEqual(r['resource'],(0,))
  r=arbit(pre,[proof((0,),pre,a),proof((1,),pre,a)]);self.assertFalse(r['changed'])
 def test_maximal_original_batch_and_refusal(self):
  pre=fake_state(10);a=fake_state(11);b=fake_state(11,loads=(0.,)*4)
  r=arbit(pre,[proof((0,),pre,b),proof((1,),pre,b),proof((0,1),pre,a,mass=F(1,2),facets=4,coords=8)])
  self.assertEqual(r['baseline'],(0,1));self.assertEqual(r['resource'],(0,1));self.assertEqual(r['max_qualified_count'],2)
  r=arbit(pre,[proof((0,),pre,b,status='refused'),proof((1,),pre,b,status='refused')]);self.assertIsNone(r['resource'])
 def test_missing_duplicate_cross_scope_refused(self):
  pre=fake_state(10);p=proof((0,),pre,fake_state(11));q=proof((1,),pre,fake_state(11));spec=[dict(subset=(0,),mass=pair(F(1,4))),dict(subset=(1,),mass=pair(F(1,4)))]
  kw=dict(owner_sha=OWNER,root_sha=ROOT,plan_sha=PLAN,source_pin=SOURCE,h_sha=H,safe=(True,)*4,active=(0,1))
  with self.assertRaises(ValueError):arbitrate(spec,[p],pre,**kw)
  with self.assertRaises(ValueError):arbitrate(spec,[p,p],pre,**kw)
  bad=copy.deepcopy(q);bad['scope']['root_sha']=digest('other');bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'})
  with self.assertRaises(ValueError):arbitrate(spec,[p,bad],pre,**kw)
 def test_exhaustive_independent_oracle(self):
  rng=random.Random(584);pre=fake_state(10)
  for _ in range(100):
   ps=[]
   for ss in ((0,),(1,),(0,1)):
    st='qualified' if rng.randrange(3) else 'refused';post=fake_state(11,loads=tuple(rng.randrange(1,4)/10 for i in range(4)),ca=tuple(rng.randrange(2)/10 for i in range(4)))
    ps.append(proof(ss,pre,post,mass=F(rng.randrange(1,4),8),tonic=rng.randrange(2),facets=rng.randrange(1,3),coords=rng.randrange(3,5),status=st))
   qa=[v for v in ps if v['status']=='qualified'];got=arbit(pre,ps)
   if not qa:self.assertIsNone(got['resource']);continue
   base=min(qa,key=lambda v:(-len(v['subset']),F(*v['cost_branch']),v['cost_tonic'],v['subset']))
   alts=[]
   for v in qa:
    if v is base or len(v['subset'])!=len(base['subset']) or F(*v['cost_branch'])>F(*base['cost_branch']) or v['cost_tonic']>base['cost_tonic'] or v['facets']<base['facets'] or v['coordinates']<base['coordinates']:continue
    av=v['post']['previous_load']+v['post']['previous_ca_by_zone']+[v['post']['previous_ca']];bv=base['post']['previous_load']+base['post']['previous_ca_by_zone']+[base['post']['previous_ca']]
    if all(x<=y for x,y in zip(av,bv)) and any(x<y for x,y in zip(av,bv)):alts.append(v)
   expected=min(alts,key=lambda v:(tuple(v['post']['previous_load']+v['post']['previous_ca_by_zone']+[v['post']['previous_ca']]),v['subset'])) if alts else base
   self.assertEqual(got['baseline'],base['subset']);self.assertEqual(got['resource'],expected['subset'])
 def test_matched_prefix_divergence_and_no_hidden_root(self):
  pre=fake_state(10);p=proof((0,),pre,fake_state(11,loads=(.2,.3,.2,.2)));q=proof((1,),pre,fake_state(11));arb=arbit(pre,[p,q])
  r=dict(pre_sha=OWNER,pre_rng=digest('rng'),snapshot_sha=ROOT,pre_resource=pre,shadow={},candidates=[dict(subset=v['subset'],proof=v) for v in (p,q)],arbitration=arb,selected=(0,),receipt={'frame':{'tick':11}},branch_rows=[],local_rows=[],measured_branch=[],stock_rows=[],joint_local_group=None,actual_tonic_units=0,stage_sha=None,resource={})
  t=copy.deepcopy(r);t['selected']=(1,)
  a=dict(records=[r],spent=[1,4],tonic_spent_units=0,route_ticks=1,chain='a',status='running');b=dict(a,records=[t],chain='b')
  result=common_prefix(a,b);self.assertEqual(result['common_actual_ticks'],0);self.assertIsNotNone(result['first_selection_divergence'])
  t['snapshot_sha']='bad'
  with self.assertRaises(AssertionError):common_prefix(a,b)
if __name__=='__main__':unittest.main()
