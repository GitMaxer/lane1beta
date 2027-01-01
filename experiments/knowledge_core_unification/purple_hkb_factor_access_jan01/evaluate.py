"""Frozen independent-factor held access with live source descriptor discovery."""
import json,collections,sys,time
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from world import create,SPLITS,PHASES,descriptor_key,FACETS,DROLES
from factor import Theta,Policy,score,sha
from bridge import issue_proposal,receive_proposal,parse
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.lattice import Field
from experiments.knowledge_core_unification.hkb.superposition import _probe,Slot
from experiments.knowledge_core_unification.hkb.body import _receipt
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.purple_hkb_sparse_route_certificate_jan01.adapter import Route
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.interval import error_bound
SINGLE={'top_k':16,'max_score':.0008,'min_margin':.035,'min_coverage':1.}
def same(a,b):return all(getattr(a,k)==getattr(b,k) for k in ('status','identity','anchor','events','groups','pins','intervals','facets'))

class CurrentBank:
 """Complete current qualified descriptor bank + explicit unqualified variants."""
 def __init__(self,body,registry,scope,time,predicates):
  self.body=body;self.owner=body.owner;self.state=body._state();self.registry=registry;self.scope=scope;self.time=time;self.predicates=predicates;self.rosters={};self.descriptors={};self.unqualified={};self.bank_meta={};self.allkeys=set();o=self.owner
  for pin,row in o._active.values():
   assert o._atlas.current(o._owner,pin);self.allkeys.update(o._keys(row))
  contexts=sorted({k[1] for k in self.allkeys if k[0]==scope and k[2]==time and k[3] in predicates});roles=sorted(set(r for pred in predicates for r in o.roles[pred]));self.rosters={'context':contexts,'role':roles}
  for factor,ids in self.rosters.items():
   qualified={};blocked={};meta={}
   for identity in ids:
    k=descriptor_key(registry,factor,identity);q=_probe(k);f=factual(o,q);assert same(f.evidence,o.read(q.wire(),exhaustive=True))
    is_qualified=(f.evidence.status=='observed' and f.paired.mask==sum(1<<j for j in FACETS) and not f.conflict_mask and not f.insufficient_mask)
    if is_qualified:qualified[identity]=(f.paired,f.evidence.pins)
    else:
     # Only uncertain raw source possibilities to veto, never candidate authority.
     variants=[]
     for pin,row in o._active.values():
      if row.chart_key!=(*registry,f'{factor}-descriptor') or row.left!=identity or not row.present or row.after_levels is None:continue
      levels=dict(row.after_levels);field=Field(tuple((i,levels[i],w) for i,w in row.after if i in levels));variants.append((field,_receipt(pin)))
     blocked[identity]=tuple(variants)
    meta[identity]=dict(status=f.evidence.status,qualified=is_qualified,pins=f.evidence.pins,paired=f.paired.rows,conflict_mask=hex(f.conflict_mask),insufficient_mask=hex(f.insufficient_mask),unqualified_variant_count=len(blocked.get(identity,())))
   self.descriptors[factor]=qualified;self.unqualified[factor]=blocked;self.bank_meta[factor]=meta
 def live(self):assert self.body._state()==self.state
 def factor(self,factor,pred,cue,weights,policy):
  self.live();allowed=self.rosters['context'] if factor=='context' else self.owner.roles[pred]
  bank={k:v for k,v in self.descriptors[factor].items() if k in allowed};unc={k:v for k,v in self.unqualified[factor].items() if k in allowed};return score(bank,cue,weights,policy,unc)
 def route(self,context,role,pred,content):
  require(context in self.rosters['context'] and role in self.owner.roles[pred],'actual current context/role schema');pair=self.owner.roles[pred];target=pair[1-pair.index(role)];return Route((self.scope,context,self.time),pred,role,target,content)
 def source_fields(self,route):
  prefix=(*route.location,route.predicate,route.from_role);rows={}
  for key in sorted(k for k in self.allkeys if k[:5]==prefix):
   full=key+(route.to_role,);q=_probe(full);f=factual(self.owner,q);assert same(f.evidence,self.owner.read(q.wire(),exhaustive=True))
   if f.paired.rows:rows[full]=f
  return rows

def flat(bank,content):
 rows=[]
 for k,f in bank.items():
  d,c,n=distance(content,f.paired)
  if d is not None and c>=SINGLE['min_coverage']:rows.append((d,-c,k,f))
 rows.sort(key=lambda r:r[:3]);e=error_bound(.5)
 if not rows:return None
 a=rows[0];margin=rows[1][0]-a[0] if len(rows)>1 else float('inf')
 if a[0]-e<=SINGLE['max_score']<a[0]+e or a[0]>SINGLE['max_score'] or margin<=SINGLE['min_margin']+2*e:return None
 return a[2]

class Content:
 def __init__(self,bank):self.b=bank;self.memo={};self.receipts={};self.count=collections.Counter();self.times=collections.defaultdict(float)
 def query(self,pred,context,role,content):
  if context is None or role is None:return None,None,None
  key=(pred,context,role,content.rows);self.count['requested']+=1
  if key not in self.memo:
   route=self.b.route(context,role,pred,content);t=time.perf_counter_ns();raw=issue_proposal(self.b.body,(route,),**SINGLE);verified=receive_proposal(raw,self.b.body,(route,),**SINGLE);self.times['bridge_verified_ns']+=time.perf_counter_ns()-t;assert verified.canonical==raw;f=parse(raw);k=None if f['body']['selected'] is None else tuple(f['body']['selected'][1]);t=time.perf_counter_ns();fields=self.b.source_fields(route);direct=flat(fields,content);self.times['actual_flat_full_ns']+=time.perf_counter_ns()-t;assert k==direct
   receipt=None
   if k is not None:
    if k not in self.receipts:
     q=_probe(k).wire();r=self.b.body.read(q);fct=fields[k];assert r.factual['status']=='observed' and r.geometry['status']=='recovered' and tuple(r.geometry['address'])==k and r.factual['pins']==fct.evidence.pins and r.geometry['proof']==Slot.from_facts(k,fct).proof and self.b.body.verify_read(r,q)
     self.receipts[k]=dict(address=k,target=fct.evidence.identity,pins=fct.evidence.pins,proof=r.geometry['proof'],epoch=r.epoch,generation=r.generation,directory=r.source_directory)
    receipt=self.receipts[k]
    h=f['body']['routes'][0]['hits'][0];assert tuple(h['address'])==k and h['proof']==receipt['proof'] and tuple(tuple(x) for x in h['pins'])==receipt['pins']
   self.memo[key]=(k,direct,receipt);self.count['computed']+=1
  return self.memo[key]

def current_input(body,key,field,pins):
 f=factual(body.owner,_probe(key));assert same(f.evidence,body.owner.read(_probe(key).wire(),exhaustive=True));assert f.evidence.status=='observed' and f.paired.rows==field.rows and f.evidence.pins==pins

def run(seed,theta,policies):
 body,samples,reg,scope,clock,preds,ops,w=create(seed);start=theta.pin;statics=[];dynamic=[];receipts=[];receipt_idx={};phases=[]
 for i,s in enumerate(samples):statics.append(dict(index=i,kind=s.kind,predicate=s.predicate,context=s.context.rows,role=s.role.rows,content=s.content.rows,context_key=s.context_key,role_key=s.role_key,context_pins=s.context_pins,role_pins=s.role_pins,true_context=s.true_context,true_role=s.true_role,expected_routes=s.expected_routes,expected_candidates=s.expected_candidates))
 def receipt_ref(r):
  if r is None:return None
  token=encode(r)
  if token not in receipt_idx:receipt_idx[token]=len(receipts);receipts.append(r)
  return receipt_idx[token]
 for pi,phase in enumerate(PHASES):
  op=None if pi==0 else ops[pi-1]();assert op is None or op.status=='source_and_memory_current';assert theta.pin==start
  bank=CurrentBank(body,reg,scope,clock,preds);session=Content(bank);rows=[]
  for i,s in enumerate(samples):
   current_input(body,s.context_key,s.context,s.context_pins);current_input(body,s.role_key,s.role,s.role_pins)
   true_context=s.true_context if s.true_context in bank.descriptors['context'] else None;true_role=s.true_role if s.true_role in bank.descriptors['role'] and s.true_role in body.owner.roles[s.predicate] else None
   expected=s.expected_routes[pi];assert expected==(true_context,true_role) if true_context is not None and true_role is not None else expected is None
   target=s.expected_candidates[pi];oracle,_,oracle_receipt=session.query(s.predicate,expected[0] if expected else None,expected[1] if expected else None,s.content);assert oracle==target,(seed,phase,s.kind,oracle,target)
   out=dict(index=i,phase=phase,expected_route=expected,expected_candidate=target,expected_factors=(true_context,true_role),oracle_candidate=oracle,oracle_receipt=receipt_ref(oracle_receipt),methods={})
   for mode in policies:
    ss=[]
    for factor,marker in (('context',s.context),('role',s.role)):
     weight=theta.weights[factor] if mode=='learned' else (1/8,)*8;p=Policy(**policies[mode][factor]['policy']);ss.append(bank.factor(factor,s.predicate,marker,weight,p))
    context,role=(x.winner for x in ss);selected=(context,role) if context is not None and role is not None else None;k,flat_k,receipt=session.query(s.predicate,context,role,s.content);assert k==flat_k
    out['methods'][mode]=dict(route=selected,candidate=k,flat=flat_k,receipt=receipt_ref(receipt),factors=[dict(winner=z.winner,score=z.score,margin=z.margin,coverage=z.coverage,status=z.status,veto_count=len(z.veto),veto_identities=sorted(set(y[0] for y in z.veto))) for z in ss])
   rows.append(out)
  dynamic.extend(rows);phases.append(dict(phase=phase,state=bank.state,source_change=None if op is None else asdict(op),rosters=bank.rosters,descriptor_meta=bank.bank_meta,counts=dict(session.count),times=dict(session.times)));print(seed,w,phase,len(rows),'learned match',sum(r['methods']['learned']['candidate']==r['expected_candidate'] for r in rows),'uniform match',sum(r['methods']['uniform']['candidate']==r['expected_candidate'] for r in rows),flush=True)
 result=dict(seed=seed,width=w,theta_sha=theta.pin,inputs=statics,dynamic=dynamic,receipts=receipts,phases=phases)
 # Lossless world evidence split: immutable inputs/receipts/phase metadata,
 # then five independent phase files with all primary/secondary dynamic rows.
 base=encode({k:v for k,v in result.items() if k!='dynamic'});require(len(base)<=500000,'per-world static evidence budget');Path(f'held-{seed}-base.json').write_bytes(base)
 for phase in PHASES:
  part=encode(dict(seed=seed,base_sha=sha256(base).hexdigest(),phase=phase,dynamic=[row for row in dynamic if row['phase']==phase]));require(len(part)<=500000,'per-phase evidence budget');Path(f'held-{seed}-{phase}.json').write_bytes(part)
 return result


def summarize(data):
 out={}
 for phase in PHASES:
  rows=[r for d in data for r in d['dynamic'] if r['phase']==phase];m={}
  for mode in rows[0]['methods']:
   routes=[r for r in rows if r['methods'][mode]['route'] is not None];p=[r for r in rows if r['methods'][mode]['candidate'] is not None];correct=sum(r['methods'][mode]['candidate']==r['expected_candidate'] for r in p);right=sum(r['methods'][mode]['route']==r['expected_route'] for r in routes);factor_stats={}
   for j,f in enumerate(('context','role')):
    accepted=[r for r in rows if r['methods'][mode]['factors'][j]['winner'] is not None];good=sum(r['methods'][mode]['factors'][j]['winner']==r['expected_factors'][j] for r in accepted);factor_stats[f]=dict(accepted=len(accepted),correct=good,wrong=len(accepted)-good,known=sum(r['expected_factors'][j] is not None for r in rows),veto=sum(r['methods'][mode]['factors'][j]['status']=='unqualified_competitor' for r in rows))
   m[mode]=dict(route_accepted=len(routes),route_correct=right,route_wrong=len(routes)-right,proposal_accepted=len(p),proposal_correct=correct,proposal_wrong=len(p)-correct,decision_exact=sum(r['methods'][mode]['candidate']==r['expected_candidate'] for r in rows),factors=factor_stats)
  out[phase]=dict(rows=len(rows),available_route=sum(r['expected_route'] is not None for r in rows),available_content=sum(r['expected_candidate'] is not None for r in rows),methods=m)
 return out
if __name__=='__main__':
 wrapper=json.loads(Path('policy.json').read_bytes());l=wrapper['locked'];assert sha(l)==wrapper['sha256'] and sha256(Path('CODE_SHA256').read_bytes()).hexdigest()==l['code_sha']
 for f,k in [('train.json','train_sha'),('cal.json','cal_sha')]:assert sha(json.loads(Path(f).read_bytes()))==l[k]
 for manifest in ('CODE_SHA256','EVAL_SHA256'):
  for line in Path(manifest).read_text().splitlines():h,f=line.split();assert sha256(Path(f).read_bytes()).hexdigest()==h
 secondary=json.loads(Path('secondary_policy.json').read_bytes());ll=secondary['locked'];assert sha(ll)==secondary['sha256'] and ll['primary_sha']==wrapper['sha256'] and ll['train_sha']==l['train_sha'] and ll['cal_sha']==l['cal_sha'] and sha256(Path('secondary.py').read_bytes()).hexdigest()==ll['secondary_code_sha']
 theta=Theta(**l['theta']);assert theta.pin==l['theta_sha'];res=[];policies=l['policies']|ll['policies']
 for seed in SPLITS['held']:res.append(run(seed,theta,policies))
 out=summarize(res);Path('summary.json').write_text(json.dumps(out,indent=2,sort_keys=True));print(json.dumps(out,indent=2),flush=True)
