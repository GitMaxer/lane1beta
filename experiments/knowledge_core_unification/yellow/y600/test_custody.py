import copy,itertools,unittest
from dataclasses import replace
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate,finish
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,propose,transition
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,deliver,unpair
from experiments.knowledge_core_unification.yellow.y590.frontier import solve_current,canonical_sig,sig_coords,stamp,search
from experiments.knowledge_core_unification.yellow.y590.plan import _build_verified
from .custody import suffix,advance
from .policy import eligible_region,select_reference,select_dynamic,reference_spec
SAFE=(True,)*4;OWNER=digest('synthetic owner only');ROOT=digest('synthetic root only')

def fixture_scope(seed=60001):
 q,m,t=fixture(seed);g=choose(q.packet.h()>0,(7,)*4,SAFE,active_cap=2);cc,p=build(q,m,g,t);s=start(p,20);l=begin(q,m,20,p.budget,p.scale);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);return q,m,t,p,s,cc,mp,l

def synth(p,s,ss,route,events=True):
 d=propose(p,s,SAFE,ss,'correct');ds=[deliver(v,np.zeros(p.width[z],'f4')) if z in ss else None for z,v in enumerate(d['targets'])];sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8');read=[None]*4
 for z in ss:
  if events:sp[z,0,z]=1;src[0,z]=z;read[z]=(unpack(ds[z]['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z])).tolist()
 ns,r=transition(p,s,d,ds,dict(tick=s.next_tick,active=list(route),spikes=pack(sp),source=pack(src)),read);return ns,r,dict(owner_sha=OWNER,root_sha=ROOT,tick=s.next_tick,action_sha=d['sha'])

def proof(spec,ok=True):
 return stamp(dict(spec_sha=spec['sha'],id=spec['id'],owner_sha=spec['owner_sha'],root_sha=spec['root_sha'],action_sha=spec['action_sha'],tick=spec['tick'],qualified=ok,actual_mass_units=spec['current_mass_units'],actual_requested_facts_sha=spec['requested_facts_sha'],actual_tonic_units=0,physical_authority=False))
class Tests(unittest.TestCase):
 def test_multiple_epochs_and_no_drive(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();h0=q.validate(m).payload;old=l;remaps=0;history=[]
  while s.status=='running':
   z=next(i for i,j in enumerate(s.cursor) if j<len(p.batches[i]));ss=(z,);route=(z,next(i for i in range(4) if i!=z));w=solve_current(q,m,l,t,SAFE,route,p,s,mp['facet_zone'],mp['facet_offset'],cc,ss,OWNER,ROOT,explicit=True);alts=[c for r in w['result']['region'] for c in r['feasible_frontier'] if canonical_sig(c['current_signature'])!=canonical_sig(w['reference']['reference_signature'])]
   if alts and remaps<3:
    b=_build_verified(q,m,l,t,w,alts[0]['sha']);p,cc,mp,ss=b['plan'],b['codecs'],b['mapping'],b['subset'];s=start(p,l.next_tick-1);remaps+=1
   # Explicit neutral nonempty active route before each positive receipt.
   pre=suffix(q,m,l,t,p,s,cc,mp);ns,r,sc=synth(p,s,(),route);l2,s2,rec=advance(q,m,l,t,p,s,cc,mp,r,sc,OWNER,ROOT,route,SAFE,pre);self.assertEqual(l.spent,l2.spent);self.assertEqual(l.measured,l2.measured);self.assertEqual(l.seen,l2.seen);history.append((p,s,cc,mp,r,sc,route,False));l,s=l2,s2
   pre=suffix(q,m,l,t,p,s,cc,mp);ns,r,sc=synth(p,s,ss,route);l2,s2,rec=advance(q,m,l,t,p,s,cc,mp,r,sc,OWNER,ROOT,route,SAFE,pre);v,seen=validate(q,m,l);v2,seen2=validate(q,m,l2);self.assertTrue(rec['full_requested']);self.assertFalse(rec['physical_authority']);self.assertGreater(rec['actual_added_count'],0);self.assertEqual(v[seen].tobytes(),v2[seen].tobytes());self.assertEqual(l.budget,l2.budget);self.assertEqual(ns,s2);history.append((p,s,cc,mp,r,sc,route,True));l,s=l2,s2
  self.assertGreaterEqual(remaps,2);self.assertEqual(q.validate(m).payload,h0);done=finish(q,m,l);self.assertLess(done['max_error'],1e-4);self.assertFalse(done['physical_authority'])
  # Replay all original current records from empty ledger without using
  # serialized later ledger state. Remap plan/state must be explicit.
  rledger=old
  for pp,st,codes,mapping,rec,sc,route,pos in history:
   w=suffix(q,m,rledger,t,pp,st,codes,mapping);rledger,_,_=advance(q,m,rledger,t,pp,st,codes,mapping,rec,sc,OWNER,ROOT,route,SAFE,w)
  self.assertEqual(rledger,l)
 def test_failed_attempt_dose_is_charged(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();ss=choices(p,s,SAFE)[0]['subset'];route=ss;pre=suffix(q,m,l,t,p,s,cc,mp);ns,r,sc=synth(p,s,ss,route,False);l2,_,rec=advance(q,m,l,t,p,s,cc,mp,r,sc,OWNER,ROOT,route,SAFE,pre);self.assertEqual(l2.seen,l.seen);self.assertGreater(unpair(l2.spent),0);self.assertEqual(l2.next_tick,l.next_tick+1);self.assertFalse(rec['full_requested']);self.assertEqual(unpair(rec['actual_spent']),unpair(ns.spent));self.assertFalse(rec['physical_authority'])
 def test_foreged_cursor_map_and_budget_refuse(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();z=next(i for i,b in enumerate(p.batches) if b);cur=list(s.cursor);cur[z]=1
  with self.assertRaises(ValueError):suffix(q,m,l,t,p,replace(s,cursor=tuple(cur)),cc,mp)
  with self.assertRaises(ValueError):suffix(q,m,l,t,p,replace(s,spent=(1,1024)),cc,mp)
  bad=copy.deepcopy(mp);bad['facet_offset']=list(bad['facet_offset']);bad['facet_offset'][0]=bad['facet_offset'][1];bad['facet_zone']=list(bad['facet_zone']);bad['facet_zone'][0]=bad['facet_zone'][1]
  with self.assertRaises(ValueError):suffix(q,m,l,t,p,s,cc,bad)
 def test_wrong_root_stale_witness_and_no_sham(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();ss=choices(p,s,SAFE)[0]['subset'];w=suffix(q,m,l,t,p,s,cc,mp);ns,r,sc=synth(p,s,ss,ss)
  with self.assertRaises(ValueError):advance(q,m,l,t,p,s,cc,mp,r,dict(sc,root_sha=digest('other')),OWNER,ROOT,ss,SAFE,w)
  bad=stamp({**{k:v for k,v in w.items() if k!='sha'},'remaining_nominal':[0,1]})
  with self.assertRaises(ValueError):advance(q,m,l,t,p,s,cc,mp,r,sc,OWNER,ROOT,ss,SAFE,bad)
  l2,s2,_=advance(q,m,l,t,p,s,cc,mp,r,sc,OWNER,ROOT,ss,SAFE,w)
  if s2.status=='running':
   ns,r2,sc2=synth(p,s2,(),ss)
   with self.assertRaises(ValueError):advance(q,m,l2,t,p,s2,cc,mp,r2,sc2,OWNER,ROOT,ss,SAFE,w)
 def test_region_exact_lower_current_and_no_increase_residual(self):
  h=np.zeros((64,4),'f8');h[:3,:2]=1;seen=np.zeros_like(h,bool);e=tuple(tuple((i,i,g) for i in range(4)) for g in (1.,2.,4.,.5));sig=((0,((0,0,0,0,524288),(0,1,1,1,524288))),);r=search(h,seen,e,SAFE,(0,1),.125,F(10),64,(0,),sig,explicit=True);ref=stamp(dict(signature=sig,current_mass_units=1048576));cs,why=eligible_region(r,ref,10000000);self.assertIsNone(why);self.assertTrue(cs);self.assertTrue(all(c['current_mass_units']<1048576 and c['mass_units']<=10000000 and sig_coords(c['current_signature'])=={(0,0),(0,1)} for c in cs));cs,why=eligible_region(r,ref,1);self.assertEqual(cs,[])
 def test_reference_priority_and_missing_reject(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();cur=dict(owner_sha=OWNER,root_sha=ROOT);route=tuple(i for i,b in enumerate(p.batches) if b)[:2];specs=[reference_spec(q,m,l,t,p,s,cc,mp,x['subset'],cur,SAFE,route) for x in choices(p,s,SAFE) if set(x['subset'])<=set(route)];
  for mask in itertools.product((False,True),repeat=len(specs)):
   obs=[proof(a,ok) for a,ok in zip(specs,mask)];eligible=[a for a,ok in zip(specs,mask) if ok];want=min(eligible,key=lambda a:(-len(a['subset']),a['current_mass_units'],tuple(a['subset']))) if eligible else None
   for rr in itertools.permutations(obs):self.assertEqual(select_reference(specs,list(rr)),want)
  with self.assertRaises(ValueError):select_reference(specs,[])
 def test_same_root_and_lower_current_observed_only(self):
  base=stamp(dict(id='base',owner_sha=OWNER,root_sha=ROOT,tick=21,ledger_seal='L',action_sha='A',requested_facts_sha='F',current_mass_units=10,signature_sha='s'));bo=proof(base)
  aa=[stamp(dict(id='a'+str(i),owner_sha=OWNER,root_sha=ROOT,tick=21,ledger_seal='L',action_sha=str(i),requested_facts_sha='F',current_mass_units=u,residual_nominal_units=20,signature_sha=str(i))) for i,u in enumerate((7,6,8))];r=stamp(dict(reference_sha=base['sha'],reference_observation_sha=bo['sha'],reference_full_nominal_units=20,candidates=aa));
  for mask in itertools.product((False,True),repeat=3):
   obs=[proof(a,ok) for a,ok in zip(aa,mask)];expected=min([a for a,ok in zip(aa,mask) if ok]+[base],key=lambda a:a['current_mass_units']);out=select_dynamic(base,bo,r,obs);self.assertEqual(out['selected_id'],expected['id']);self.assertFalse(out['physical_authority'])
  bad=copy.deepcopy(aa[0]);bad['requested_facts_sha']='wrong';bad=stamp({k:v for k,v in bad.items() if k!='sha'});rr=stamp(dict(reference_sha=base['sha'],reference_observation_sha=bo['sha'],reference_full_nominal_units=20,candidates=[bad]));
  with self.assertRaises(ValueError):select_dynamic(base,bo,rr,[proof(bad)])
 def test_full_route_dose_only_when_both_complete(self):
  from .run import pair_result,PHASES
  def arm(status,mass,n,remaps):return dict(status=status,counts={k:(n if k=='committed' else 0) for k in PHASES},remaps=remaps,same_current_saving_units=1,final_ledger=dict(spent=mass),max_error=1e-6,records=[])
  b=arm('qualified_complete_field',[3,4],5,0);d=arm('qualified_complete_field',[1,2],5,1);out=pair_result(b,d);self.assertTrue(out['strict_branch_dose_benefit_no_elapsed_penalty']);self.assertTrue(out['whole_route_dose_comparison_available'])
  d['counts']['committed']=6;out=pair_result(b,d);self.assertFalse(out['strict_branch_dose_benefit_no_elapsed_penalty']);self.assertTrue(out['whole_route_dose_comparison_available'])
  d['status']='global_absolute_horizon_refusal';out=pair_result(b,d);self.assertFalse(out['whole_route_dose_comparison_available']);self.assertNotIn('actual_total_branch_saving_units',out)
if __name__=='__main__':unittest.main()
