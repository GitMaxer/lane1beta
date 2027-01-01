"""Frozen held source routing; exact current HKB and flat SAME Theta controls."""
import json,time,sys,collections,statistics
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import numpy as np
from world import create,SPLITS
from theta import Theta,Policy,scores,choose,sha
from bridge import issue_proposal,receive_proposal,parse
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.superposition import _probe,Slot
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hkb.content_search import distance
from experiments.knowledge_core_unification.purple_hkb_sparse_route_certificate_jan01.adapter import Route
from experiments.knowledge_core_unification.purple_hkb_complete_issuance_jan01.interval import error_bound
# Frozen Wave5 scalar/context-gap thresholds, no held tuning.
FIXED={'max_score':.0008,'min_margin':.035,'min_coverage':1.,'min_context_gap':.02}
SINGLE={'top_k':16,'max_score':FIXED['max_score'],'min_margin':FIXED['min_margin'],'min_coverage':FIXED['min_coverage']}
PHASES=('initial','acquired','revised','revoked')
def same_frame(a,b):return all(getattr(a,k)==getattr(b,k) for k in ('status','identity','anchor','events','groups','pins','intervals','facets'))

def flat_bank(body,options):
 owner=body.owner;out={};allkeys=set()
 for pin,row in owner._active.values():
  assert owner._atlas.current(owner._owner,pin)
  allkeys.update(owner._keys(row))
 for ri,(place,pred,role,target) in enumerate(options):
  prefix=(*place,pred,role);fields={}
  for k in sorted(z for z in allkeys if z[:5]==prefix):
   key=k+(target,);q=_probe(key);f=factual(owner,q);assert same_frame(f.evidence,owner.read(q.wire(),exhaustive=True))
   if f.paired.rows:fields[key]=f
  out[ri]=fields
 return out

def flat_single(bank,route,content):
 hits=[]
 for k,f in bank[route].items():
  s,c,n=distance(content,f.paired)
  if s is not None and c>=FIXED['min_coverage']:hits.append((s,c,k,Slot.from_facts(k,f).proof,f.evidence.pins))
 hits.sort(key=lambda r:(r[0],-r[1],r[2]))
 if not hits:return None,None
 s,c,k,proof,pins=hits[0];e=error_bound(.5);gap=(hits[1][0]-s) if len(hits)>1 else float('inf')
 if s-e<=FIXED['max_score']<s+e or s>FIXED['max_score'] or gap<=FIXED['min_margin']+2*e:return None,None
 return k,(proof,pins)

class ReadSession:
 def __init__(self,body,options):
  self.body=body;self.options=options;self.epoch=body._state();self.bank=flat_bank(body,options);self.memo={};self.fixedmemo={};self.receipts={};self.counts=collections.Counter();self.times=collections.defaultdict(float)
 def live(self):assert self.body._state()==self.epoch
 def route(self,i,content):return Route(*self.options[i],content)
 def receipt(self,k):
  if k not in self.receipts:
   q=_probe(k).wire();r=self.body.read(q);f=factual(self.body.owner,_probe(k));assert f.evidence.status=='observed' and r.factual['status']=='observed' and r.geometry['status']=='recovered' and tuple(r.geometry['address'])==k and r.geometry['proof']==Slot.from_facts(k,f).proof and r.factual['pins']==f.evidence.pins and self.body.verify_read(r,q)
   self.receipts[k]=dict(address=k,target=f.evidence.identity,source_pins=f.evidence.pins,proof=r.geometry['proof'],epoch=r.epoch,generation=r.generation,directory=r.source_directory,read_sha=r.request_sha)
  return self.receipts[k]
 def single(self,route,content):
  if route is None:return None,None,None
  key=(route,content.rows);self.counts['single_requests']+=1
  if key not in self.memo:
   self.live();r=(self.route(route,content),);t=time.perf_counter_ns();raw=issue_proposal(self.body,r,**SINGLE);verified=receive_proposal(raw,self.body,r,**SINGLE);self.times['bridge_verified_ns']+=time.perf_counter_ns()-t;assert verified.canonical==raw;f=parse(raw);selected=f['body']['selected'];k=None if selected is None else tuple(selected[1]);t=time.perf_counter_ns();flat,proof=flat_single(self.bank,route,content);self.times['flat_ns']+=time.perf_counter_ns()-t;assert k==flat,(route,k,flat,f['body']['status']);receipt=None
   if k is not None:
    receipt=self.receipt(k);assert proof==(receipt['proof'],receipt['source_pins']);hit=f['body']['routes'][0]['hits'][0];assert tuple(hit['address'])==k and hit['proof']==receipt['proof'] and tuple(tuple(x) for x in hit['pins'])==receipt['source_pins']
   self.memo[key]=(k,flat,receipt);self.counts['single_computed']+=1
  return self.memo[key]
 def fixed(self,content):
  k=content.rows;self.counts['fixed_requests']+=1
  if k not in self.fixedmemo:
   self.live();rs=tuple(self.route(i,content) for i in range(len(self.options)));t=time.perf_counter_ns();p=self.body.propose(rs,top_k=16,min_coverage=.5);self.times['fixed_ns']+=time.perf_counter_ns()-t;assert len(p.routes)==len(rs);rows=[]
   for ri,out in enumerate(p.routes):
    assert out['eligible']==len(out['hits']) # complete global competitor enumeration
    for h in out['hits']:
     rows.append((h['distance'],h['coverage'],tuple(h['address']),ri,h['proof'],h['pins']))
   rows.sort(key=lambda x:(x[0],-x[1],x[2]));selected=None;route=None;receipt=None
   if rows:
    best=rows[0];margin=rows[1][0]-best[0] if len(rows)>1 else 1.;other=[z[0] for z in rows if z[2][:2]!=best[2][:2]];gap=min(other)-best[0] if other else None
    if best[0]<=FIXED['max_score'] and margin>=FIXED['min_margin'] and best[1]>=FIXED['min_coverage'] and gap is not None and gap>=FIXED['min_context_gap']:
     selected=best[2];route=best[3];receipt=self.receipt(selected);assert receipt['proof']==best[4] and receipt['source_pins']==best[5]
   self.fixedmemo[k]=(route,selected,receipt);self.counts['fixed_computed']+=1
  return self.fixedmemo[k]

def run(seed,theta,policy):
 body,samples,opts,ops,width=create(seed);start_theta=theta.pin;rows=[];phases=[]
 # Precompute access routing only from external observed marker fields before
 # mutating M. Each same query uses this same frozen selector throughout.
 routes=[choose(scores(theta,s.marker),policy) for s in samples]
 for pi,stage in enumerate(PHASES):
  if pi:
   ch=ops[pi-1]();assert ch.status=='source_and_memory_current';assert theta.pin==start_theta
  else:ch=None
  session=ReadSession(body,opts);prior=body._state();assert theta.pin==start_theta
  for i,sample in enumerate(samples):
   # Independent marker source corroboration retained, no M target identity fed
   # into the selector or any training. Input field and receipt unchanged.
   f=factual(body.owner,_probe(sample.marker_key));assert same_frame(f.evidence,body.owner.read(_probe(sample.marker_key).wire(),exhaustive=True));assert f.evidence.status=='observed' and f.paired.rows==sample.marker.rows and set(f.evidence.pins)==set(sample.marker_pins)
   target=sample.expected[pi];rt=routes[i];rscore=scores(theta,sample.marker);assert choose(rscore,policy)==rt
   pred,flat,receipt=session.single(rt,sample.content);oracle,_,oracle_receipt=session.single(sample.route,sample.content);assert oracle==target,(seed,stage,sample.kind,sample.route,oracle,target)
   fixed_route,fixed,fixed_receipt=session.fixed(sample.content)
   rows.append(dict(seed=seed,width=width,phase=stage,index=i,kind=sample.kind,truth_route=sample.route,truth_candidate=target,theta_route=rt,route_score=asdict(rscore),theta_candidate=pred,flat_theta_candidate=flat,fixed_route=fixed_route,fixed_candidate=fixed,oracle_candidate=oracle,theta_receipt=receipt,fixed_receipt=fixed_receipt,oracle_receipt=oracle_receipt,marker_key=sample.marker_key,marker_pins=sample.marker_pins,marker_rows=sample.marker.rows,content_rows=sample.content.rows,source_epoch=prior[0],generation=prior[1],directory=prior[2],theta_sha=theta.pin))
  phases.append(dict(phase=stage,source_state=prior,operation=None if ch is None else asdict(ch),counts=dict(session.counts),times_ns=dict(session.times)));print(seed,width,stage,'queries',len(samples),'theta_match',sum(r['theta_candidate']==r['truth_candidate'] for r in rows[-len(samples):]),'PASS',flush=True)
 return dict(seed=seed,width=width,samples=len(samples),theta_sha=theta.pin,rows=rows,phases=phases)

def summarize(data):
 rows=[r for d in data for r in d['rows']];out={}
 for stage in PHASES:
  rr=[r for r in rows if r['phase']==stage];m={}
  for method,route,candidate in [('theta','theta_route','theta_candidate'),('flat_same_theta','theta_route','flat_theta_candidate'),('fixed','fixed_route','fixed_candidate'),('route_oracle','truth_route','oracle_candidate')]:
   rt=[r for r in rr if r[route] is not None];p=[r for r in rr if r[candidate] is not None];good=sum(r['truth_candidate'] is not None and r[candidate]==r['truth_candidate'] for r in p);right=sum(r['truth_route'] is not None and r[route]==r['truth_route'] for r in rt)
   m[method]=dict(route_accepted=len(rt),route_correct=right,route_wrong=len(rt)-right,proposal_accepted=len(p),proposal_correct=good,proposal_wrong=len(p)-good,exact_decision=sum(r[candidate]==r['truth_candidate'] for r in rr),missing_known=sum(r['truth_candidate'] is not None and r[candidate] is None for r in rr))
  out[stage]=dict(rows=len(rr),known_route=sum(r['truth_route'] is not None for r in rr),known_source=sum(r['truth_candidate'] is not None for r in rr),methods=m,worlds={str(d['seed']):{k:sum(r[k] is not None and r[k]==r['truth_candidate'] for r in d['rows'] if r['phase']==stage) for k in ('theta_candidate','flat_theta_candidate','fixed_candidate','oracle_candidate')} for d in data})
 return out
if __name__=='__main__':
 wrapper=json.loads(Path('policy.json').read_bytes());l=wrapper['locked'];assert sha(l)==wrapper['sha256'] and sha256(Path('CODE_SHA256').read_bytes()).hexdigest()==l['code_sha']
 for filename,key in [('train.json','train_sha'),('cal.json','cal_sha')]:assert sha(json.loads(Path(filename).read_bytes()))==l[key]
 for manifest in ('CODE_SHA256','EVAL_SHA256'):
  for line in Path(manifest).read_text().splitlines():h,f=line.split();assert sha256(Path(f).read_bytes()).hexdigest()==h
 theta=Theta(**l['theta']);assert theta.pin==l['theta_sha'];policy=Policy(**l['policy']);data=[]
 for seed in SPLITS['held']:
  data.append(run(seed,theta,policy));Path('held.json').write_bytes(encode(data))
 total=summarize(data);Path('summary.json').write_text(json.dumps(total,indent=2,sort_keys=True));print(json.dumps(total,indent=2),flush=True)
