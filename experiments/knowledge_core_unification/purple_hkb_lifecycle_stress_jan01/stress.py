"""Locked randomized source lifecycle stress across exact raw/sole carriers.

The operation generator uses only independent authored source/history state,
not outcomes from any candidate carrier. Source journal replay is an exact
reference; expected paired masks/ordinals additionally checked directly from
declared group fields. No native/gpu claim. No source authorization from
proposal frames. All data synthetic; no private checkpoint bytes exported.
"""
from pathlib import Path
from hashlib import sha256
from time import perf_counter
from collections import Counter
from dataclasses import asdict
import json,random
from ..hkb.bound_world import world,report,HOME,_levels
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import Observation,Query,encode,decode
from ..hkb.superposition import Memory,_probe
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.joint import factual
from ..hkb.content_search import distance
from ..purple_hkb_complete_issuance_jan01.interval import error_bound
from ..purple_hkb_public_interface_jan01.interface import BodyInterface,Write,Revoke
from ..purple_compact_sole_jan01.gate import CompactGate
from ..purple_compact_sole_jan01.carrier import CodecPolicy
from ..purple_hkb_sparse_route_certificate_jan01.adapter import Route
from ..purple_hkb_unified_carrier_jan01 import bridge
from ..purple_hkb_fast_bridge_jan01.bridge import Endpoint
from ..purple_hkb_checkpoint_jan01 import checkpoint as rawcp
from ..purple_hkb_sole_checkpoint_jan01 import checkpoint as solecp

SEEDS=(20603,20609,20617)
STEPS=60
TYPES=('stock','hybrid','compact','flat')
RESERVED=tuple(f'new-{i}'for i in range(8))
SUBJECTS=tuple(f'held-{i}'for i in range(12))+RESERVED

def key(k):return (*HOME,'sense','agent',k,'patient')
def digest(x):return sha256(x).hexdigest()
def sid(k,g):return f'obs-{k}.{g}'
def active(ref,k,g):return ref._active.get(sid(k,g))
def revision(ref,s):
 h=ref._atlas._heads.get(s);return (h.pin.revision+1,h.pin.revision)if h else(0,None)
def write(ref,k,g,state,*,event=None):
 e=event or 'obs-'+k;rev,prior=revision(ref,e+'.'+g);return Write(report(e,g,k,state,revision=rev),prior)
def source_apply(body,ops):
 for o in ops:
  if type(o)is Write:body.write(o.packet,expected_prior=o.expected_prior)
  else:body.revoke(o.receipt)

def operation(ref,states,rng,step):
 k=rng.choice(SUBJECTS[1:]);groups=('red','blue');chosen=states[rng.choice(tuple(states))];a=[g for g in groups if active(ref,k,g) is not None]
 modes=('pair','single','revoke','replay','rollback','aba','conflict','pair')
 mode=modes[(step-1)%len(modes)]
 if step==1:return 'initial_acquire',tuple(write(ref,RESERVED[0],g,chosen)for g in groups)
 if mode=='pair':return 'pair',tuple(write(ref,k,g,chosen)for g in groups)
 if mode=='single':return 'single',(write(ref,k,rng.choice(groups),chosen),)
 if mode=='revoke':return ('revoke',(Revoke(_receipt(active(ref,k,rng.choice(a))[0])),))if a else('acquire_single',(write(ref,k,'red',chosen),))
 if mode=='replay':
  if not a:return 'acquire_single',(write(ref,k,'blue',chosen),)
  pin,row=active(ref,k,rng.choice(a));packet=next(v for op,v in reversed(ref._journal)if op=='write'and decode(v)['source']==row.source);return 'replay',(Write(packet,row.revision),)
 if mode=='rollback':
  one=write(ref,k,'red',chosen);return 'rollback',(one,Write(one.packet,-1))
 if mode=='aba':
  # Construct retraction receipts from a source-only independent reference
  # journal, NOT from tested M or unverified caller-provided hashes.
  tmp=KnowledgeBody.loads(ref.dumps());e=f'transient-{step}';ops=tuple(write(tmp,k,g,chosen,event=e)for g in groups);source_apply(tmp,ops);rv=tuple(Revoke(_receipt(tmp._active[e+'.'+g][0]))for g in groups);return 'aba',ops+rv
 # Disagree on purpose, with independent authored groups; some facets may
 # still be consensual and must remain known, not blanket refusal.
 other=states[rng.choice(tuple(states))];return 'conflict',(write(ref,k,'red',chosen),write(ref,k,'blue',other))

def boot(seed,t,*,tight=False):
 w=world(seed,12,reserved=RESERVED);o=w.body
 if t=='stock':return BodyInterface(Memory.acquire(o,('sense',),seed=seed,width=256),o)
 if t=='hybrid':return BodyInterface(HybridMemory.acquire(o,('sense',),seed=seed,width=512),o)
 policy=CodecPolicy(('sense',),seed,representation=t,locality='context'if t=='compact'else'direct',column_cache_budget=1<<20,decision_cache_budget=1<<19)
 if tight:
  # Fresh second source owner with same authored state and measured tight
  # complete combined budget. No unsafe internal cap mutation.
  cap=CompactGate(o,policy,500000).allocation()['combined'];o=world(seed,12,reserved=RESERVED).body
 else:cap=500000
 return CompactGate(o,policy,cap)

def cp_module(t):return rawcp if t in ('stock','hybrid')else solecp

def declared_expected(ref,k):
 vals=[active(ref,k,g)for g in ('red','blue')];rows=[a[1]for a in vals if a is not None]
 if len(rows)<2:return {}
 a,b=rows;x=dict(a.after);y=dict(b.after);la=dict(a.after_levels);lb=dict(b.after_levels)
 return {i:(la[i],x[i])for i in x.keys()&y.keys() if x[i]==y[i]and la[i]==lb[i]}

def independent_oracle(facts,route,*,top_k):
 scores=[]
 for k,f in facts.items():
  if not f.paired.rows or not (route.cue.mask&f.paired.mask):continue
  sc,cv,n=distance(route.cue,f.paired,.5)
  if cv>=.5:scores.append((sc,-cv,key(k)))
 scores.sort();e=error_bound(.5);n=len(scores);status='unknown';selected=None
 if n:
  best=scores[0][0];gap=scores[1][0]-best if n>1 else float('inf')
  if best-e<=.4<best+e:status='numerical_abstain'
  elif best>.4:status='distance_abstain'
  elif gap<=.01:status='ambiguous'
  elif gap<=.01+2*e:status='numerical_abstain'
  else:status='candidate_only';selected=scores[0][2]
 return status,selected,n

def run(seed,steps=STEPS):
 w=world(seed,12,reserved=RESERVED);ref=w.body;states=w.states;rng=random.Random(seed);models={t:boot(seed,t,tight=t=='compact')for t in TYPES};initial_old={t:b.read(_probe(key('held-0')).wire()).factual for t,b in models.items()};rows=[];counts=Counter()
 for step in range(1,steps+1):
  mode,ops=operation(ref,states,rng,step);old_j=ref.dumps();before={t:b._state()for t,b in models.items()};old_endpoints={t:Endpoint(b)for t,b in models.items()};cp0={t:cp_module(t).capture(b).sha256 for t,b in models.items()}if mode=='rollback'else{}
  if mode!='rollback':source_apply(ref,ops)
  t0=perf_counter();detail={}
  for t,b in tuple(models.items()):
   if mode=='rollback':
    try:b.write(ops);raise AssertionError('invalid partial transaction committed')
    except (ValueError,TypeError):pass
    assert cp_module(t).capture(b).sha256==cp0[t]and b.owner.dumps()==old_j and b._state()==before[t];counts['rollback']+=1
   else:
    change=b.write(ops);assert b.owner.dumps()==ref.dumps();counts['committed']+=1
    if change.status=='source_committed_memory_pending':
     assert t=='compact'and step==1;counts['pending']+=1;prior_q=_probe(key('held-0')).wire();f=b.read(prior_q);assert f.factual==initial_old[t]and f.geometry['status']=='pending_memory';assert b._state()[1]is None
     cp=solecp.capture(b,pending_operations=ops);c=solecp.restore(cp.raw,expected_sha256=cp.sha256);assert same_checkpoint(solecp,c,cp,ops);assert c.resume(budget=500000).status=='source_and_memory_current';b=c;models[t]=b
    else:assert change.status=='source_and_memory_current'
    if b._state()!=before[t]:
     r=(Route(HOME,'sense','agent','patient',factual(ref,_probe(key('held-0'))).paired),)
     # Prior endpoints bound to another restored object may remain valid in
     # that old object. Only current owner mutation is a stale-source check.
     if old_endpoints[t].body is b:
      try:old_endpoints[t].issue_proposal(r);raise AssertionError('stale endpoint accepted')
      except ValueError:counts['stale_refusal']+=1
   if step%7==0:
    m=cp_module(t);cp=m.capture(b);c=m.restore(cp.raw,expected_sha256=cp.sha256);assert m.capture(c).raw==cp.raw and c.owner.dumps()==ref.dumps();b=c;models[t]=b;counts['checkpoint']+=1
   assert b.owner.dumps()==ref.dumps()
   detail[t]=dict(epoch=b._state()[0],generation=b._state()[1],directory=b._state()[2])
  # independent direct source computation and independently declared groups;
  # compare the full source factual receipt after each actual mutation.
  facts={k:factual(ref,_probe(key(k)))for k in SUBJECTS}
  for k,f in facts.items():
   expected=declared_expected(ref,k);observed={i:(l,tuple(v))for i,l,v in f.paired.rows}
   # Different independently observed simplex values might coincide up to
   # Atlas declared tolerance; exact equal pairs are mandatory. Pairs no
   # independently supported source group must remain absent.
   assert expected.keys()<=observed.keys()
   if len([g for g in ('red','blue')if active(ref,k,g)is not None])<2:assert not observed
   for i,(l,v)in expected.items():assert observed[i][0]==l and max(abs(x-y)for x,y in zip(observed[i][1],v))<1e-8
  for t,b in models.items():
   for k,f in facts.items():
    q=_probe(key(k)).wire();a=b.read(q);expect=asdict(f.evidence)|{'micro_mask':hex(f.micro_mask),'level_mask':hex(f.level_mask),'conflict_mask':hex(f.conflict_mask),'insufficient_mask':hex(f.insufficient_mask),'known_levels':f.levels};assert a.factual==expect
    if f.paired.rows:
     assert a.geometry['status']=='recovered';assert a.geometry['levels']==tuple((i,l)for i,l,_ in f.paired.rows);assert max((abs(x-y)for (_,u),(_,v)in zip(a.geometry['relations'],tuple((i,v)for i,_,v in f.paired.rows),strict=True)for x,y in zip(u,v,strict=True)),default=0)<=1e-8
    else:assert a.geometry['status']!='recovered'
    counts['read']+=1
   assert b.read(_probe(key('held-0')).wire()).factual==initial_old[t];counts['old_retained']+=1
   # Stable reference cue selected independently from always untouched old source.
   r=Route(HOME,'sense','agent','patient',facts['held-0'].paired);e=Endpoint(b);receiver=Endpoint(b)
   for top in (1,4):
    target=independent_oracle(facts,r,top_k=top);expected=bridge.issue_proposal(b,(r,),top_k=top,max_pages=256);fast=e.issue_proposal((r,),top_k=top,max_pages=256);assert fast==expected and receiver.receive_proposal(bridge.pack_snapshot(fast),(r,),top_k=top,max_pages=256).canonical==fast
    frame=bridge.parse(fast)['body'];candidate=frame['routes'][0]['candidate'];candidate=tuple(candidate)if candidate else None;assert (frame['routes'][0]['status'],candidate,frame['routes'][0]['eligible'])==target
    counts['proposal']+=1
  rows.append(dict(step=step,mode=mode,operations=len(ops),source_journal_sha=digest(ref.dumps()),source_epoch=ref._atlas.epoch,states=detail,counts=dict(counts),ms=(perf_counter()-t0)*1e3))
 return dict(seed=seed,steps=steps,counts=dict(counts),rows=rows)

def same_checkpoint(m,c,cp,ops):return m.capture(c,pending_operations=ops).raw==cp.raw
if __name__=='__main__':
 out=[];p=Path(__file__).with_name('results.json')
 for seed in SEEDS:
  data=run(seed);out.append(data);p.write_text(json.dumps(out,indent=2)+'\n');print(seed,data['counts'],flush=True)
