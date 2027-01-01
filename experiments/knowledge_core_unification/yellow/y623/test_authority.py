"""Synthetic arithmetic and actual archive read-only replay; no new native ticks."""
import unittest,copy,json,os
from pathlib import Path
from dataclasses import replace,asdict
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,validate
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,propose,transition
from experiments.knowledge_core_unification.yellow.y485.online import digest,pack,unpack,deliver,unpair
from experiments.knowledge_core_unification.yellow.y440.exact import allocate
from experiments.knowledge_core_unification.yellow.y600.custody import suffix,advance
from experiments.knowledge_core_unification.yellow.y561.staged import Scope
from experiments.knowledge_core_unification.yellow.y619.mapping import Q,positive_entries
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp
from .search import choose_mapping
from . import search as sm
from . import authority as au
SAFE=(True,)*4;OWNER=digest('synthetic owner');ROOT=digest('synthetic current root');RNG=digest('synthetic RNG');RS=digest('synthetic resource')

def bare_stock(p,s,ss,route,base=None,events=False):
 d=propose(p,s,SAFE,ss,'correct');ds=[None]*4;sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8');read=[None]*4
 for z in ss:
  ds[z]=deliver(d['targets'][z],base if base is not None else np.zeros(p.width[z],'f4'),adjust=allocate,radius=16)
  if events:sp[z,0,z]=1;src[0,z]=z;read[z]=(unpack(ds[z]['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z])).tolist()
 ns,r=transition(p,s,d,ds,dict(tick=s.next_tick,active=list(route),spikes=pack(sp),source=pack(src)),read);return ns,r,dict(owner_sha=OWNER,root_sha=ROOT,tick=s.next_tick,action_sha=d['sha'])

def synthetic_fixture():
 q,m,tt=fixture(62301)
 # Synthetic equal-strength local positive alternatives, intentional old
 # strongest-afferent tie first; all future geometry stays ordinary.
 for t in tt:
  for b in range(t.k):t.w_syn[b,2*b]=t.w_syn[b,2*b+1]
 caps=tuple(len(valid(t)) for t in tt);g=choose(q.packet.h()>0,caps,SAFE,active_cap=2);cc,p=build(q,m,g,tt,budget_multiple=1.);s=start(p,20);l=begin(q,m,20,p.budget,p.scale);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);z=next(j for j,bs in enumerate(p.batches) if bs);route=(z,next(j for j in range(4) if j!=z));ns,r,sc=bare_stock(p,s,(z,),route,events=True);old= suffix(q,m,l,tt,p,s,cc,mp);l,s,_=advance(q,m,l,tt,p,s,cc,mp,r,sc,OWNER,ROOT,route,SAFE,old);z=next(j for j,i in enumerate(s.cursor) if i<len(p.batches[j]));route=(z,next(j for j in range(4) if j!=z));base=np.zeros(p.width[z],'f4');target=unpack(propose(p,s,SAFE,(z,),'correct')['targets'][z]);base[target>0]=np.float32(2**30);_,r,sc=bare_stock(p,s,(z,),route,base=base);assert r['deliveries'][z]['status']=='numeric_refusal';cur=dict(owner_sha=OWNER,root_sha=ROOT,rng=RNG,clock=[l.next_tick-1]*2,resource=dict(sha=RS),source_pin=l.source_pin,h_sha=l.h_sha);br=[None]*4;br[z]=dict(raw_input=pack(base));raw=dict(receipt=r,actual_tonic_units=0,branch_rows=br,measured_branch=[None]*4,synthetic_only=True);stock=dict(scope=asdict(Scope(OWNER,ROOT,r['decision']['sha'],l.next_tick,4,'observed_current')),raw=raw,sha=digest(raw),restored=dict(root_sha=ROOT,rng=RNG,clock=cur['clock'],resource_sha=RS,same_life=True));return q,m,tt,p,s,cc,mp,l,z,route,cur,stock

class Synthetic(unittest.TestCase):
 def test_search_support_cardinality_and_alternates(self):
  _,_,tt=fixture(62302);t=tt[0]
  for b in range(t.k):t.w_syn[b,2*b]=t.w_syn[b,2*b+1]
  for n in (1,2,3,4):
   base=np.zeros(t.d,'f4');target=base.copy();ch=[]
   for j,(b,e,g) in enumerate(valid(t)[:n]):
    u=50000+j;target[e]=np.float32(u)/np.float32(Q);base[e]=np.float32(2**30);ch.append(dict(fact=[8,j],branch=b,electrode=e,gain=g,value=float(F(u,Q)*F(float(g))),old_units=u))
   scope={k:digest('synthetic '+k) for k in ('owner_sha','root_sha','source_pin','h_sha','old_plan_sha','original_stock_probe_sha','original_ledger_seal')};scope.update(actual_base_sha=pack(base)['sha'],old_target_sha=pack(target)['sha'],tick=21,zone=0,actual_current_route=[0,1],current_safe=[True]*4);u=sum(x['old_units'] for x in ch);r=choose_mapping(t,base,target,ch,scope,1.,2e-5,u+100000,u+100000);self.assertEqual(r['status'],'exact_typed_nominal_candidate_only');c=r['candidate'];self.assertEqual(c['new_current_units'],u);self.assertEqual(c['mode'],'same_physical_branch');self.assertEqual(len(c['entries']),n);self.assertTrue(all(x['new_branch']==x['original_branch'] and x['new_electrode']!=x['original_electrode'] for x in c['entries']));self.assertFalse(c['physical_authority'])
 def test_independent_small_exact_branch_assignment_and_mass_oracle(self):
  import random,itertools
  rng=random.Random(62303);_,_,tt=fixture(62303);t=tt[0];tol=2e-7;eps=F(float(tol))
  for trial in range(60):
   n=1+trial%4;base=np.asarray([rng.choice((0.,2**30,2**-16,2**-18)) for _ in range(t.d)],dtype='f4');target=np.zeros(t.d,'f4');ch=[]
   for j,(b,e,g) in enumerate(valid(t)[:n]):
    u=rng.randrange(4,16);target[e]=np.float32(u)/np.float32(Q);ch.append(dict(fact=[8,j],branch=b,electrode=e,gain=g,value=float(F(u,Q)*F(float(g))),old_units=u))
   scope={k:digest('synthetic '+k) for k in ('owner_sha','root_sha','source_pin','h_sha','old_plan_sha','original_stock_probe_sha','original_ledger_seal')};scope.update(actual_base_sha=pack(base)['sha'],old_target_sha=pack(target)['sha'],tick=21,zone=0,actual_current_route=[0,1],current_safe=[True]*4);cap=sum(x['old_units'] for x in ch);old=tuple(x['branch'] for x in ch);mask=t.mask.numpy();w=t.w_syn.numpy();found=[]
   # Independent exhaustive enumeration of all allowed actual positive
   # electrode options and all low integer totals, not Y619 bitset/interval
   # helpers. Distinct branches guarantee distinct physical electrodes.
   for bs in itertools.permutations(old):
    lists=[]
    for c,b in zip(ch,bs):
     opt=set();fact=F(float(c['value']));oldamp=F(c['old_units'],Q)*F(float(c['gain']))
     for e in np.flatnonzero(mask==b):
      gain=F(float(w[b,e]))
      if gain<=F(1,1000000):continue
      for u in range(1,cap+1):
       v=np.float32(u)/np.float32(Q);x=F(u,Q)*gain
       if abs(x-fact)<=eps and abs(x-oldamp)<=eps and np.float32(np.float32(base[e]+v)-base[e])==v:opt.add(u)
     lists.append(opt)
    totals={sum(us) for us in itertools.product(*lists) if sum(us)<=cap}
    if totals:found.append((max(totals),bs==old))
   r=choose_mapping(t,base,target,ch,scope,1.,tol,cap,cap);self.assertNotEqual(r['status'],'bounded_unknown_refusal')
   if not found:self.assertIsNone(r['candidate']);continue
   best=max(found);self.assertEqual(r['candidate']['new_current_units'],best[0]);self.assertEqual(r['candidate']['mode']=='same_physical_branch',best[1]);self.assertTrue(np.array_equal((base+unpack(r['candidate']['new_target']))-base,unpack(r['candidate']['new_target'])))
 def test_unknown_refusal_even_if_partial_witness(self):
  fake=dict(status='bounded_unknown',exact_identical_total_feasible=True,nominal_candidate=dict(new_current_units=1));
  with patch.object(sm,'solve_mode',return_value=fake):r=choose_mapping(None,None,None,None,None,None,None,None,None)
  self.assertEqual(r['status'],'bounded_unknown_refusal');self.assertIsNone(r['candidate'])
 def test_ordinary_residual_after_explicit_typed_synthetic_current(self):
  q,m,tt,p,s,cc,mp,l,z,route,cur,stock=synthetic_fixture();before=asdict(l);old_plan=asdict(p);old_state=asdict(s)
  # This is explicitly a synthetic comparator/raw fixture. Independent
  # native replay must not be bypassed in actual use; tested below on archive.
  with patch.object(au,'replay',return_value=(s,0,0)):
   b,ob=au.prepare(q,m,l,tt,p,s,cc,mp,cur,SAFE,route,stock,None)
  self.assertIsNotNone(b);self.assertEqual(b['typed']['new_current_units'],b['typed']['old_current_units']);self.assertEqual(len([v for row in b['plan'].batches for v in row]),1)
  base=unpack(stock['raw']['receipt']['deliveries'][z]['base']);_,r,sc=bare_stock(b['plan'],b['state'],(z,),route,base=base,events=True);self.assertTrue(r['qualified'][z]);br=[None]*4;br[z]=dict(typed_current_map_sha=b['typed']['sha'],typed_base_exact=True,raw_input=pack(base));actual=dict(receipt=r,branch_rows=br,synthetic_only=True);
  with patch.object(au,'replay',return_value=(s,0,0)):after,continuation,rec=au.append(q,m,l,tt,p,s,cc,mp,b,ob,actual,sc,stock,cur,SAFE,route,None)
  self.assertIsNotNone(continuation);self.assertEqual(rec['status'],'standard_residual_epoch_ready');self.assertEqual(asdict(l),before);self.assertEqual(asdict(p),old_plan);self.assertEqual(asdict(s),old_state);self.assertEqual(continuation['codecs'],cc);newp,newst=continuation['plan'],continuation['state'];self.assertEqual(newp.batches,tuple(tuple(row[i+(1 if j==z else 0):]) for j,(row,i) in enumerate(zip(p.batches,s.cursor,strict=True))));self.assertEqual(continuation['suffix'],suffix(q,m,after,tt,newp,newst,cc,mp));v0,seen0=validate(q,m,l);v,seen=validate(q,m,after);self.assertEqual(v[seen0].tobytes(),v0[seen0].tobytes());self.assertEqual(seen.sum()-seen0.sum(),ob['requested_coordinates']);self.assertEqual(after.next_tick,l.next_tick+1);self.assertEqual(after.budget,l.budget);self.assertEqual(unpair(after.spent)-unpair(l.spent),F(b['typed']['new_current_units'],Q));self.assertFalse(rec['physical_authority'])
  bad=copy.deepcopy(actual);bad['branch_rows'][z]['typed_base_exact']=False
  with patch.object(au,'replay',return_value=(s,0,0)):
   with self.assertRaises(ValueError):au.append(q,m,l,tt,p,s,cc,mp,b,ob,bad,sc,stock,cur,SAFE,route,None)
   with self.assertRaises(ValueError):au.append(q,m,l,tt,p,s,cc,mp,b,ob,actual,dict(sc,root_sha=digest('other')),stock,cur,SAFE,route,None)
   forged=dict(b,proof=stamp({**{k:v for k,v in b['proof'].items() if k!='sha'},'new_current_units':0}))
   with self.assertRaises(ValueError):au.append(q,m,l,tt,p,s,cc,mp,forged,ob,actual,sc,stock,cur,SAFE,route,None)
  # Ordinary residual can finish all remaining facts with standard maps,
  # using synthetic measured arithmetic only, no native claim.
  cur_l,cur_p,cur_s=after,newp,newst
  while cur_s.status=='running':
   zz=next(j for j,i in enumerate(cur_s.cursor) if i<len(cur_p.batches[j]));rr=(zz,next(j for j in range(4) if j!=zz));_,rc,sc1=bare_stock(cur_p,cur_s,(zz,),rr,events=True);w=suffix(q,m,cur_l,tt,cur_p,cur_s,cc,mp);cur_l,cur_s,_=advance(q,m,cur_l,tt,cur_p,cur_s,cc,mp,rc,sc1,OWNER,ROOT,rr,SAFE,w)
  fv,fs=validate(q,m,cur_l);self.assertTrue(np.array_equal(fs,q.packet.h()>0));self.assertEqual(fv[seen0].tobytes(),v0[seen0].tobytes());self.assertLessEqual(unpair(cur_l.spent),unpair(cur_l.budget))
 def test_reject_ordinary_physics_refusal_or_other_support(self):
  q,m,tt,p,s,cc,mp,l,z,route,cur,stock=synthetic_fixture();bad=copy.deepcopy(stock);bad['raw']['receipt']['deliveries'][z]['status']='exact';bad['sha']=digest(bad['raw'])
  with patch.object(au,'replay',return_value=(s,0,0)):
   with self.assertRaises(ValueError):au.prepare(q,m,l,tt,p,s,cc,mp,cur,SAFE,route,bad,None)
   with self.assertRaises(ValueError):au.prepare(q,m,l,tt,p,s,cc,mp,dict(cur,root_sha=digest('stale')),SAFE,route,stock,None)

ARCH=Path(os.environ.get('Y623_Y611_ARCHIVE','zap_four_zone_raw/y611/28671.json'))
@unittest.skipUnless(ARCH.exists(),'actual archive remains local')
class Archive(unittest.TestCase):
 def test_actual_numeric_refusal_and_generalized_typed_map(self):
  from experiments.knowledge_core_unification.yellow.y621.lock import reconstruct
  from experiments.knowledge_core_unification.yellow.y611.prior import verify_binding
  a=json.loads(ARCH.read_text());q,m,tt,l,p,s,cc,mp,t,row,prior=reconstruct(a);cur=row['current'];safe=tuple(row['safe']);route=tuple(row['route']);b,pp,st,bnd=verify_binding(q,m,l,tt,safe,route,cur,row['panel'],row['nomination']);cand,ob=au.prepare(q,m,l,tt,pp,st,b['codecs'],b['mapping'],cur,safe,route,row['stock_probe'],a['trees']);self.assertEqual(cand['typed']['new_target']['sha'],'c52355bc2994aeac03b957942d5a36f4e10267aee3e7d9c44a65ee6221cf6886');self.assertEqual(cand['typed']['new_current_units'],940849);self.assertEqual(ob['actual_stock_inverse_checks'],0);self.assertFalse(cand['proof']['physical_authority'])
if __name__=='__main__':unittest.main()
