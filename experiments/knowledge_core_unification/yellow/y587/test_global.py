"""Detached exact global ledger and exhaustive resource-policy oracles."""
import unittest,random,copy
from dataclasses import replace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import Batch,State,pack,unpack,digest,pair,deliver,exact_sum
from experiments.knowledge_core_unification.yellow.y557.plan import Plan,material,verify,start,propose,transition
from experiments.knowledge_core_unification.yellow.y584.resources import stamp
from experiments.knowledge_core_unification.yellow.y584.arbitration import dominance
from experiments.knowledge_core_unification.yellow.y584.test_arbitration import fake_state,OWNER,ROOT
from .ledger import ledger,step_projection,attach_candidate,actual_commit
from .arbitration import choose,progress
def fake_plan(specs):
 """Synthetic immutable plan: zone lists of (positive positions,mass)."""
 bs=[]
 for spec in specs:
  row=[]
  for pos,m in spec:
   k=len(pos);total=int(m*2**22);assert F(total,2**22)==m and total>=k
   units=np.zeros(4,dtype=np.int64);units[:k]=1;units[k-1]+=total-k
   q=(units.astype(np.float32)/2**22).astype(np.float32);sh=np.zeros_like(q);sh[:k]=q[:k][::-1]
   row.append(Batch(tuple(pos),tuple(range(k)),tuple(range(k)),pack(q),pack(sh),pair(exact_sum(q)),not np.array_equal(q,sh)))
  bs.append(tuple(row))
 while len(bs)<4:bs.append(())
 nominal=sum((F(*b.mass) for row in bs for b in row),F(0));p=Plan(source_pin=digest('source'),h_sha=digest('h'),g_sha=digest('g'),zone_sha=digest('zone'),map_pins=tuple(digest(z) for z in range(4)),electrodes=((0,1,2,3),)*4,gains=((1.,1.,1.,1.),)*4,width=(4,)*4,batches=tuple(bs),scale=1.,nominal=pair(nominal),budget=pair(nominal*2),active_cap=2,max_ticks=64,branch_tol=2e-5,identity='')
 p=replace(p,identity=digest(material(p)));assert verify(p);return p
def actual_raw(plan,s,ss,*,qualified=True):
 d=propose(plan,s,(True,)*4,ss);deliveries=[None]*4;rb=[None]*4;sp=np.zeros((4,1,128),dtype='f4');src=np.full((1,128),-1,dtype='i8')
 for z in ss:
  de=deliver(d['targets'][z],np.zeros(4,dtype='f4'));deliveries[z]=de
  if qualified:
   sp[z,0,0]=1;src[0,z]=z;rb[z]=(unpack(de['realized']).astype('f8')*np.asarray(plan.gains[z])).tolist()
 f=dict(tick=s.next_tick,active=[0,1],spikes=pack(sp),source=pack(src));ns,rec=transition(plan,s,d,deliveries,f,rb)
 return dict(receipt=rec),ns
def fake_proof(plan,s,ss,pre,post,tonic=0,qualified=True):
 raw,ns=actual_raw(plan,s,ss,qualified=qualified);m=sum((F(*v['mass']) for v in raw['receipt']['deliveries'] if v is not None),F(0))
 coords={(z,pos) for z in ss for pos in plan.batches[z][s.cursor[z]].positions};facets={(z,pos//4) for z,pos in coords};status='qualified' if qualified else 'refused'
 spec=dict(subset=ss,mass=pair(m));c=dict(subset=ss,status=status,raw=raw,sha=digest(raw))
 pr=stamp(dict(subset=ss,status=status,scope=dict(owner_sha=OWNER,root_sha=ROOT,action_sha=digest(ss),tick=s.next_tick,n_zones=4,kind='observed_current'),pre_resource_sha=pre['sha'],plan_sha=plan.identity,source_pin=plan.source_pin,h_sha=plan.h_sha,safe=[True]*4,active=[0,1],cost_branch=pair(m),cost_tonic=tonic,qualified_count=len(ss) if qualified else 0,facets=len(facets) if qualified else 0,coordinates=len(coords) if qualified else 0,post=post,resource_sha=digest(['res',ss]),raw_sha=c['sha'],physical_authority=False,energy_authority=False))
 return spec,pr,attach_candidate(plan,s,spec,c,pr),raw
def decide(plan,s,pre,rows):
 specs,proofs,ls,_=zip(*rows)
 return choose(specs,proofs,ls,pre,ledger(plan,s),owner_sha=OWNER,root_sha=ROOT,plan_sha=plan.identity,source_pin=plan.source_pin,h_sha=plan.h_sha,safe=(True,)*4,active=(0,1))
class Tests(unittest.TestCase):
 def setUp(self):
  self.p=fake_plan([[(range(2),F(1,8))],[(range(2),F(1,4))],[],[]]);self.s=start(self.p,10);self.pre=fake_state(10)
 def test_ledger_complete_order_invariance(self):
  p=fake_plan([[(range(2),F(1,8)),(range(4,6),F(1,4))],[(range(2),F(3,8))],[],[]]);s=start(p,10);completed=[]
  def walk(st):
   b=ledger(p,st)
   if b['complete']:completed.append(F(*b['actual_spent']));return
   eligible=[z for z in (0,1) if st.cursor[z]<len(p.batches[z])]
   ss=[(z,) for z in eligible]+([tuple(eligible)] if len(eligible)==2 else [])
   for a in ss:
    q=step_projection(p,st,a);ns=State(q['next_index'],q['next_tick'],tuple(q['cursor']),tuple(q['spent']),'support_complete' if q['complete'] else 'running',digest([st.chain,a]));walk(ns)
  walk(s);self.assertGreater(len(completed),2);self.assertTrue(all(x==F(*p.nominal) for x in completed))
 def test_partial_not_equal_nominal_and_shadow_zero(self):
  ns,c=actual_commit(self.p,self.s,*self._raw_args((1,)));l=c['actual'];self.assertFalse(l['complete']);self.assertEqual(F(*l['actual_spent']),F(1,4));self.assertEqual(F(*l['pending_nominal']),F(1,8))
  raw,_=actual_raw(self.p,ns,());n2,c=actual_commit(self.p,ns,raw,(),digest(raw));self.assertEqual(n2.spent,ns.spent);self.assertFalse(c['actual']['complete'])
 def _raw_args(self,ss):
  r,_=actual_raw(self.p,self.s,ss);return r,ss,digest(r)
 def test_corrupt_spent_and_partial_status(self):
  bad=replace(self.s,spent=(1,8))
  with self.assertRaises(ValueError):ledger(self.p,bad)
  bad=replace(self.s,status='support_complete')
  with self.assertRaises(ValueError):ledger(self.p,bad)
  bad=replace(self.s,index=64,status='horizon_refusal');r=ledger(self.p,bad);self.assertFalse(r['complete']);self.assertEqual(r['actual_spent'],(0,1));self.assertGreater(r['necessary_remaining_ticks'],r['remaining_horizon'])
 def test_refused_positive_cannot_commit_or_debit(self):
  raw,_=actual_raw(self.p,self.s,(0,),qualified=False);self.assertGreater(F(*raw['receipt']['spent']),0)
  with self.assertRaises(ValueError):actual_commit(self.p,self.s,raw,(0,),digest(raw))
  z=fake_proof(self.p,self.s,(0,),self.pre,fake_state(11),qualified=False);self.assertIsNone(z[2]['actual_after'])
 def test_current_higher_mass_allowed_global_exact_budget(self):
  a=fake_state(11,loads=(.3,.3,.2,.2));b=fake_state(11,loads=(.2,.3,.2,.2))
  rows=[fake_proof(self.p,self.s,(0,),self.pre,a,tonic=1),fake_proof(self.p,self.s,(1,),self.pre,b,tonic=0),fake_proof(self.p,self.s,(0,1),self.pre,b,qualified=False)]
  r=decide(self.p,self.s,self.pre,rows);self.assertEqual(r['progress_baseline'],(0,));self.assertEqual(r['resource'],(1,));self.assertEqual(F(*r['branch_mass_delta']),F(1,8));self.assertEqual(r['tonic_delta'],-1)
  ns,c=actual_commit(self.p,self.s,rows[1][3],(1,),digest(rows[1][3]));raw,_=actual_raw(self.p,ns,(0,));ns2,c2=actual_commit(self.p,ns,raw,(0,),digest(raw));self.assertTrue(c2['actual']['complete']);self.assertEqual(F(*ns2.spent),F(*self.p.nominal))
 def test_no_tonic_or_resource_compensation(self):
  a=fake_state(11,loads=(.3,.3,.2,.2));base=fake_proof(self.p,self.s,(0,),self.pre,a,tonic=1)
  for b,t in [(fake_state(11,loads=(.2,.3,.2,.2)),2),(fake_state(11,loads=(.2,.3,.2,.2),ca=(.1,0.,0.,0.)),1),(fake_state(11,loads=(.3,.3,.2,.2),atp=(.81,.8,.8,.8)),1),(fake_state(11,loads=(.2,.4,.2,.2)),1)]:
   alt=fake_proof(self.p,self.s,(1,),self.pre,b,tonic=t);r=decide(self.p,self.s,self.pre,[base,alt]);self.assertFalse(r['changed'])
 def test_no_hidden_progress_loss_and_new_baseline(self):
  p=fake_plan([[(range(2),F(1,8))],[((0,4,8),F(1,4))],[],[]]);s=start(p,10)
  rows=[fake_proof(p,s,(0,),self.pre,fake_state(11,loads=(.1,)*4)),fake_proof(p,s,(1,),self.pre,fake_state(11,loads=(.3,)*4))]
  r=decide(p,s,self.pre,rows);self.assertEqual(r['original_batch_first_diagnostic'],(0,));self.assertEqual(r['progress_baseline'],(1,));self.assertEqual(r['resource'],(1,))
 def test_resealed_wrong_ledger_rejected(self):
  rows=[fake_proof(self.p,self.s,(0,),self.pre,fake_state(11)),fake_proof(self.p,self.s,(1,),self.pre,fake_state(11))]
  z=list(rows[1]);bad=copy.deepcopy(z[2]);bad['actual_after']['actual_spent']=(0,1);bad['actual_after']['sha']=digest({k:v for k,v in bad['actual_after'].items() if k!='sha'});bad['sha']=digest({k:v for k,v in bad.items() if k!='sha'});z[2]=bad
  with self.assertRaises(ValueError):decide(self.p,self.s,self.pre,[rows[0],tuple(z)])
 def test_independent_exhaustive_policy_oracle(self):
  rng=random.Random(587)
  for _ in range(80):
   sizes=[rng.randrange(1,5),rng.randrange(1,5)];p=fake_plan([[(range(k),F(rng.randrange(1,5),8))] for k in sizes]+[[],[]]);s=start(p,10)
   rows=[]
   for ss in ((0,),(1,),(0,1)):
    post=fake_state(11,loads=tuple(rng.randrange(1,4)/10 for i in range(4)),ca=tuple(rng.randrange(2)/10 for i in range(4)))
    rows.append(fake_proof(p,s,ss,self.pre,post,tonic=rng.randrange(3),qualified=bool(rng.randrange(3))))
   got=decide(p,s,self.pre,rows);qa=[v[1] for v in rows if v[1]['status']=='qualified']
   if not qa:self.assertIsNone(got['resource']);continue
   def k(v):return (-v['facets'],-v['coordinates'],-v['qualified_count'],F(*v['cost_branch']),v['cost_tonic'],v['subset'])
   base=min(qa,key=k);alts=[]
   for v in qa:
    if v is base or progress(v)!=progress(base) or v['cost_tonic']>base['cost_tonic']:continue
    av=v['post']['previous_load']+v['post']['previous_ca_by_zone'];bv=base['post']['previous_load']+base['post']['previous_ca_by_zone']
    if all(x<=y for x,y in zip(av,bv)) and any(x<y for x,y in zip(av,bv)):alts.append(v)
   expected=min(alts,key=lambda v:(tuple(v['post']['previous_load']+v['post']['previous_ca_by_zone']+[v['post']['previous_ca']]),v['cost_tonic'],F(*v['cost_branch']),v['subset'])) if alts else base
   self.assertEqual(got['progress_baseline'],base['subset']);self.assertEqual(got['resource'],expected['subset'])
if __name__=='__main__':unittest.main()
