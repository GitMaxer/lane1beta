"""Source-domain-aware detached exact candidate corroboration."""
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from hashlib import sha256
from experiments.knowledge_core_unification.hkb.contract import encode,require
from experiments.knowledge_core_unification.hkb.body import _receipt,_id
from lineage import full
from active import QUESTIONS,OROLES,enumerate_complete,expected_partition
from snapshot_graph import GraphSnapshot
from factor import sha
CHANNELS=('a','alias','b','c')
DOMAIN_ROWS=(('a','domain-A'),('alias','domain-A'),('b','domain-B'),('c','domain-C'))
ACTIONS=tuple((q,c) for q in QUESTIONS for c in CHANNELS)
CAP=6

@dataclass(frozen=True)
class Registry:
 owner:str
 rows:tuple=DOMAIN_ROWS
 def current(self,body):
  require(type(self)is Registry and self.owner==body._namespace() and type(self.rows)is tuple and all(type(row)is tuple and len(row)==2 and type(row[1])is str and row[1] for row in self.rows) and tuple(row[0] for row in self.rows)==CHANNELS,'invalid trusted source-domain registry')
  return dict(self.rows)
 def wire(self):return (self.owner,self.rows)

def key(scope,qid,name,channel):
 require(name in QUESTIONS and channel in CHANNELS,'unknown observation route')
 return (scope,'query-evidence-'+channel,0,'observe-'+name,OROLES[0],qid,OROLES[1])

def read_channel(body,reg,scope,qid,name,channel):
 body._source_ready();st=body._state();domains=reg.current(body);k=key(scope,qid,name,channel);f=full(body.owner,k);e=f.evidence;raw=[];post=Counter()
 for pin,row in body.owner._active.values():
  if k[:-1] in tuple(body.owner._keys(row)):
   require(body.owner._atlas.current(body.owner._owner,pin),'stale observation receipt');post[_id(row.scope,row.event)]+=1
   if row.present:raw.append((row.right,_receipt(pin),row.group))
 require(dict(post)==dict(body.owner._postings.get(k[:-1],{}))==dict(body.gate.incidence.postings.get(k[:-1],{})),'incomplete channel source roster')
 require(len(raw)<=32,'channel witness cap');raw=tuple(sorted(raw));qualified=e.status=='observed' and e.identity is not None and len(e.groups)>=2 and bool(e.pins)
 conflict=len({x[0] for x in raw})>1 or e.status in ('conflict','contradictory')
 status='conflict' if conflict else 'qualified' if qualified and raw and all(x[0]==e.identity for x in raw) else 'weak' if raw else 'unavailable'
 body._source_ready();require(body._state()==st,'channel source epoch changed')
 return dict(name=name,channel=channel,domain=domains[channel],key=k,status=status,value=e.identity if status=='qualified' else None,pins=e.pins,groups=e.groups,raw=raw)

def classify(observations,mode):
 require(mode in ('single','channel_count','strict'),'corroboration policy');out=[]
 for q in QUESTIONS:
  xs=tuple(x for x in observations if x['name']==q)
  if not xs:continue
  claims={r[0] for x in xs for r in x['raw']};qual=[x for x in xs if x['status']=='qualified']
  if any(x['status']=='conflict' for x in xs) or len(claims)>1:status='conflict';value=None;support=()
  elif not qual:status='unqualified';value=None;support=()
  else:
   support=()
   if mode=='single':support=(qual[0],)
   else:
    pairs=[]
    for a,b in combinations(qual,2):
     if a['channel']==b['channel'] or (mode=='strict' and a['domain']==b['domain']):continue
     if set(a['groups'])&set(b['groups']) or set(a['pins'])&set(b['pins']):continue
     if a['value']==b['value']:pairs.append((a,b))
    if pairs:support=min(pairs,key=lambda p:tuple(x['channel'] for x in p))
   status=('single_qualified' if mode=='single' else 'corroborated') if support else 'uncorroborated';value=support[0]['value'] if support else None
  out.append(dict(name=q,status=status,value=value,channels=tuple(x['channel'] for x in support),domains=tuple(x['domain'] for x in support),pins=tuple(x['pins'] for x in support)))
 return tuple(out)

def constrain(paths,observations,mode):
 c=classify(observations,mode)
 if any(x['status']=='conflict' for x in c):return (), 'conflicting_observations',c
 support=tuple(paths)
 for x in c:
  if x['status'] in ('single_qualified','corroborated'):support=tuple(p for p in support if p.val(x['name'])==x['value'])
 # Uncorroborated/weak raw claims are never positive narrowing evidence. But a
 # strict candidate (or the whole remaining support) incompatible with all
 # acquired raw claims is a cross-question conflict, not a license to ignore it.
 raw_constraints={x['name']:r[0] for x in observations for r in x['raw']}
 if support and not any(all(p.val(k)==v for k,v in raw_constraints.items()) for p in support):return (), 'cross_question_conflict',c
 return support,'no_eligible_path' if not support else 'candidate_only' if len(support)==1 else 'ambiguous_paths',c

def direct_filter(paths,observations,mode):
 # Independent direct flat semantics: no reuse classify/filter, no same-domain count.
 valid={}
 for q in QUESTIONS:
  xs=[x for x in observations if x['name']==q];all_claims={r[0] for x in xs for r in x['raw']}
  if len(all_claims)>1 or any(x['status']=='conflict' for x in xs):return (), 'conflicting_observations'
  for val in all_claims:
   qualified=[x for x in xs if x['status']=='qualified' and x['value']==val]
   ok=False
   for a in qualified:
    if mode=='single':ok=True
    for b in qualified:
     if a is b or a['channel']==b['channel'] or (mode=='strict' and a['domain']==b['domain']):continue
     if not set(a['pins']).intersection(b['pins']) and not set(a['groups']).intersection(b['groups']):ok=True
   if ok:valid[q]=val
 p=tuple(p for p in paths if all(p.val(k)==v for k,v in valid.items()))
 if p and not any(not any(z.val(x['name'])!=r[0] for x in observations for r in x['raw']) for z in p):return (), 'cross_question_conflict'
 return p,'no_eligible_path' if not p else 'candidate_only' if len(p)==1 else 'ambiguous_paths'

def best_pairs(avail,domains,mode='strict'):
 out={}
 for q in QUESTIONS:
  pairs=[(-avail[q,c]*avail[q,d],(c,d)) for c,d in combinations(CHANNELS,2) if mode!='strict' or domains[c]!=domains[d]]
  cost,pair=min(pairs);out[q]=(-cost,pair)
 return out

def static_plan(paths,avail,domains):
 pair=best_pairs(avail,domains);p={q:pair[q][0] for q in QUESTIONS};scores=[];ops=0
 for subset in combinations(QUESTIONS,3):
  u,r,n=expected_partition(paths,subset,p);ops+=n;scores.append((-u,r,subset))
 selected=min(scores)[2];return tuple((q,c) for q in selected for c in pair[q][1]),ops

def choose(paths,observations,asked,avail,domains,mode,budget):
 current={x['name']:x for x in classify(observations,mode)};out=[];ops=0
 for q,c in ACTIONS:
  if (q,c) in asked or current.get(q,{}).get('status') in ('single_qualified','corroborated'):continue
  # Exact expected pair separation conditional on trusted route availability model.
  u,r,n=expected_partition(paths,(q,),{q:1.});ops+=n;gain=len(paths)-r
  if mode=='single':chance=avail[q,c];future=1
  else:
   existing=[x for x in observations if x['name']==q and x['status']=='qualified' and (mode!='strict' or x['domain']!=domains[c]) and x['channel']!=c]
   if existing:chance=avail[q,c];future=1
   else:
    other=[avail[q,d] for d in CHANNELS if d!=c and (q,d) not in asked and (mode!='strict' or domains[c]!=domains[d])]
    if budget<2 or not other:continue
    chance=avail[q,c]*max(other);future=2
  out.append((-gain*chance/future,-u*chance,c,q))
 if not out:return None,ops
 _,_,c,q=min(out);return (q,c),ops

def frame(snapshot,q,registry,scope,qid,asked,mode):
 snapshot.current();reg=registry.current(snapshot.body);require(len(asked)<=CAP and len(set(asked))==len(asked) and set(asked)<=set(ACTIONS),'invalid acquisition roster');st=snapshot.body._state();g,r,paths=enumerate_complete(snapshot,q)
 obs=tuple(read_channel(snapshot.body,registry,scope,qid,*a) for a in asked)
 unseen=tuple(read_channel(snapshot.body,registry,scope,qid,*a) for a in ACTIONS if a not in asked)
 require(all(not x['raw'] for x in unseen),'unlisted current channel source evidence')
 if g['unresolved'] or g['cycles']:support,status,claims=(),r['status'],()
 else:support,status,claims=constrain(paths,obs,mode)
 require(snapshot.body._state()==st,'source changed in corroboration read')
 return dict(owner=snapshot.body._namespace(),state=st,graph_scope=snapshot.scope,query_scope=scope,query=qid,request_sha=sha((q['depth'],q['contexts'],q['start'],q['schedule'],q['cue'].rows)),graph_snapshot_sha=snapshot.snapshot_sha,registry_sha=sha(registry.wire()),registry=registry.wire(),mode=mode,observations=obs,claims=claims,pre_count=len(paths),remaining=len(support),support=tuple(p.wire() for p in support),status=status,source_authority=False,execution_permitted=False)
def verify(body,scope,q,registry,evidence_scope,qid,asked,mode,wire):
 require(type(wire)is bytes and 0<len(wire)<=500000,'source corroboration frame cap')
 current=GraphSnapshot(body,scope);require(encode(frame(current,q,registry,evidence_scope,qid,asked,mode))==wire,'stale/incomplete corroboration frame');return True
