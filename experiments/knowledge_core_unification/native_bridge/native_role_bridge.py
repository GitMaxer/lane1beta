#!/usr/bin/env python3
"""Detached role-source authority -> 64D native query proposal. No runtime hook, weights or token scores."""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
import hashlib,json,math,sys
import numpy as np
SCHEMA="role-query-v1"
BRIDGE="native-role-query-bridge-v1"
RUNTIME="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
MAIN="c6e3abbd86e6c25e02516b6f3d1fc92c2b45c5b7"
ROLES=frozenset(("r0","r1","r2","r3"))
ANGLE=math.radians(15.)
RIDGE=.05
VERIFY_COS=.80
CHART_DIMS=frozenset((16,64));DNATIVE=64
MAX_OCC=256;MAX_OBS=64
def require(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def typed_id(x):return type(x)is str and 0<len(x)<=256
def rev(x):return type(x)is int and 0<=x<2**31
def hexsha(x):return type(x)is str and len(x)==64 and all(c in"0123456789abcdef"for c in x)
def frozen(a):
 q=np.array(a,copy=True);q.flags.writeable=False;return q
def unit(a,dim):
 x=np.asarray(a,dtype=np.float64)
 require(x.shape==(dim,)and np.isfinite(x).all(),"finite vector shape")
 n=float(np.linalg.norm(x));require(n>1e-10 and math.isfinite(n),"nondegenerate vector")
 return x/n
def raw_direction(x):
 require(type(x)in(tuple,list)and len(x)in CHART_DIMS and all(type(v)in(int,float)and math.isfinite(v)for v in x),"chart direction domain")
 a=np.asarray(x,dtype=np.float64);unit(a,len(a));return tuple(float(v)for v in a)
def direction_sha(x):return sha(np.asarray(raw_direction(x),dtype="<f8").tobytes())
def query_sha(x):
 a=np.asarray(x,dtype="<f4");require(a.shape==(DNATIVE,)and np.isfinite(a).all(),"native query domain")
 unit(a,DNATIVE);return sha(a.tobytes())
def canonical(x):
 return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=False).encode("utf-8")
@dataclass(frozen=True)
class Source:
 source_id:str
 revision:int
 raw:bytes
 def __post_init__(self):
  require(typed_id(self.source_id)and rev(self.revision)and type(self.raw)is bytes and 0<len(self.raw)<=65536,"independent source domain")
  self.raw.decode("utf-8","strict")
@dataclass(frozen=True)
class Occurrence:
 occurrence_id:str
 source_id:str
 revision:int
 context_id:str
 anchor_id:str
 direction:tuple
 source_span:tuple # literal, byte_start, byte_end
 def __post_init__(self):
  require(all(typed_id(v)for v in(self.occurrence_id,self.source_id,self.context_id,self.anchor_id))and rev(self.revision),"occurrence authority")
  object.__setattr__(self,"direction",raw_direction(self.direction))
  require(type(self.source_span)is tuple and len(self.source_span)==3,"source span")
  literal,a,b=self.source_span
  require(type(literal)is str and 0<len(literal)<=4096 and type(a)is int and type(b)is int and 0<=a<b,"source span domain")
 def evidence(self):
  literal,a,b=self.source_span
  return {"occurrence_id":self.occurrence_id,"source_id":self.source_id,"revision":self.revision,"context_id":self.context_id,"anchor_id":self.anchor_id,"direction":list(self.direction),"source_span":{"literal":literal,"byte_start":a,"byte_end":b}}
@dataclass(frozen=True)
class ExpressionGrant:
 """An explicitly authenticated structured source request, not inferred speech intent."""
 query_raw:str
 destination_role:str
 context_id:str
 source_id:str
 revision:int
 source_span:tuple
 authorization:str="express_role"
 def __post_init__(self):
  require(type(self.query_raw)is str and 0<len(self.query_raw)<=4096 and self.destination_role in ROLES and typed_id(self.context_id)and typed_id(self.source_id)and rev(self.revision),"expression grant domain")
  require(self.authorization=="express_role"and type(self.source_span)is tuple and len(self.source_span)==3,"expression grant kind")
@dataclass(frozen=True,eq=False)
class Authority:
 """Read-only exact independent current source registry and occurrence witnesses."""
 sources:MappingProxyType
 occurrences:MappingProxyType
 context_id:str
 authority_revision:int
 def __init__(self,sources,occurrences,context_id,authority_revision):
  require(typed_id(context_id)and rev(authority_revision)and 0<len(sources)<=MAX_OCC and len(occurrences)<=MAX_OCC,"authority resource bound")
  ss={s.source_id:s for s in sources};oo={o.occurrence_id:o for o in occurrences}
  require(len(ss)==len(sources)and len(oo)==len(occurrences),"duplicate authority identity")
  for o in oo.values():
   require(o.context_id==context_id and o.source_id in ss,"foreign occurrence context")
   s=ss[o.source_id];require(s.revision==o.revision and self.span(s,o.source_span),"stale or unbound occurrence")
  object.__setattr__(self,"sources",MappingProxyType(ss));object.__setattr__(self,"occurrences",MappingProxyType(oo));object.__setattr__(self,"context_id",context_id);object.__setattr__(self,"authority_revision",authority_revision)
 @staticmethod
 def span(s,span):
  if type(span)is not tuple or len(span)!=3:return False
  literal,a,b=span
  if type(literal)is not str or type(a)is not int or type(b)is not int or not 0<=a<b<=len(s.raw):return False
  try:return s.raw[a:b].decode("utf-8","strict")==literal
  except UnicodeDecodeError:return False
 def valid_grant(self,g,query,role):
  if not isinstance(g,ExpressionGrant)or g.context_id!=self.context_id or g.query_raw!=query or g.destination_role!=role or g.source_id not in self.sources:return False
  s=self.sources[g.source_id]
  return s.revision==g.revision and self.span(s,g.source_span)and g.source_span[0]==query
@dataclass(frozen=True)
class Observation:
 """One actual paired chart-anchor / native pre-speech query observation.
 origin must be native_readonly for native qualification. No output IDs, ranks or scores."""
 observation_id:str
 anchor_id:str
 source_id:str
 revision:int
 context_id:str
 direction:tuple
 prepared:tuple
 query_sha256:str
 owner_sha256:str
 runtime_sha256:str
 origin:str
 def __post_init__(self):
  require(all(typed_id(v)for v in(self.observation_id,self.anchor_id,self.source_id,self.context_id))and rev(self.revision),"observation identity")
  object.__setattr__(self,"direction",raw_direction(self.direction))
  q=np.asarray(self.prepared,dtype=np.float32);require(query_sha(q)==self.query_sha256,"observed query bytes mismatch")
  object.__setattr__(self,"prepared",tuple(float(v)for v in q))
  require(hexsha(self.owner_sha256)and hexsha(self.runtime_sha256)and self.origin in("native_readonly","native_component","synthetic_fixture"),"observation provenance")
@dataclass(frozen=True,eq=False)
class Calibration:
 source:np.ndarray
 basis:np.ndarray
 origin:np.ndarray
 anchor_directions:MappingProxyType
 eligible:MappingProxyType
 fit_observations:tuple
 verification_observations:tuple
 owner_sha256:str
 runtime_sha256:str
 scope:str
 chart_dim:int
 rank:int
 @classmethod
 def fit(cls,train,verification,*,scope):
  require(scope in("native_readonly","native_component","synthetic_fixture")and 6<=len(train)<=MAX_OBS and 3<=len(verification)<=MAX_OBS,"bounded paired observations")
  obs=tuple(train)+tuple(verification)
  require(all(isinstance(o,Observation)and o.origin==scope for o in obs),"unqualified native/synthetic observation mix")
  require(len({o.observation_id for o in obs})==len(obs),"duplicate observation")
  require(len({o.owner_sha256 for o in obs})==len({o.runtime_sha256 for o in obs})==1,"owner/runtime drift")
  if scope in("native_readonly","native_component"):require(obs[0].runtime_sha256==RUNTIME,"unexpected actual native runtime")
  # Distinct observed source events and contexts protect against replayed identical calibration receipts.
  train_events={(o.source_id,o.revision,o.context_id)for o in train}
  verify_events={(o.source_id,o.revision,o.context_id)for o in verification}
  require(not train_events&verify_events,"same source event reused as verification")
  anchors={}
  for o in obs:
   h=direction_sha(o.direction)
   require(anchors.setdefault(o.anchor_id,h)==h,"anchor direction conflict")
  tr={a:[o for o in train if o.anchor_id==a]for a in anchors}
  vr={a:[o for o in verification if o.anchor_id==a]for a in anchors}
  require(len(anchors)>=3 and all(len(v)>=2 and len({o.context_id for o in v})>=2 for v in tr.values()) and all(vr.values()),"missing independent anchor observations")
  require(all(not ({o.context_id for o in tr[a]}&{o.context_id for o in vr[a]})for a in anchors),"verification context reused")
  dims={len(o.direction)for o in obs};require(len(dims)==1,"mixed chart dimensions");dim=next(iter(dims))
  X=np.stack([unit(o.direction,dim)for o in train]);Y=np.stack([unit(o.prepared,DNATIVE)for o in train])
  u,v=X.mean(0),Y.mean(0);A=X-u
  rank=int(np.linalg.matrix_rank(A));require(rank>=2,"inadequate chart span")
  B=np.linalg.solve(A@A.T+RIDGE*np.eye(len(A)),Y-v);require(np.isfinite(B).all(),"finite map")
  def project(d):return unit(v+((unit(d,dim)-u)@A.T)@B,DNATIVE)
  eligible={}
  for anchor,rows in vr.items():
   try:cosines=tuple(float(project(o.direction)@unit(o.prepared,DNATIVE))for o in rows)
   except ValueError:cosines=tuple()
   eligible[anchor]=cosines
  return cls(frozen(A),frozen(B),frozen(np.concatenate([u,v])),
   MappingProxyType(anchors),MappingProxyType(eligible),tuple(o.observation_id for o in train),tuple(o.observation_id for o in verification),obs[0].owner_sha256,obs[0].runtime_sha256,scope,dim,rank)
 def project(self,anchor,direction,owner_sha,runtime_sha,scope):
  require(scope==self.scope and owner_sha==self.owner_sha256 and runtime_sha==self.runtime_sha256,"calibration owner/runtime mismatch")
  require(self.anchor_directions.get(anchor)==direction_sha(direction),"unpaired live anchor")
  cosine=self.eligible.get(anchor,())
  require(cosine and min(cosine)>=VERIFY_COS,"independent query alignment unqualified")
  u,v=self.origin[:self.chart_dim],self.origin[self.chart_dim:]
  return unit(v+((unit(direction,self.chart_dim)-u)@self.source.T)@self.basis,DNATIVE)
@dataclass(frozen=True,eq=False)
class Proposal:
 query:np.ndarray
 changed:bool
 status:str
 role:str|None=None
 anchor_id:str|None=None
 occurrence_ids:tuple=()
 angle_rad:float=0.
 source_scope:str|None=None

def addressed(receipt,current,authority,grant):
 """Current receipt must be independently re-computed by the authorised role core.
 Equality is an integrity check, not an external source-authentication substitute."""
 if type(receipt)is not dict or type(current)is not dict:return None,"missing_role_receipt"
 try:
  if canonical(receipt)!=canonical(current):return None,"current_role_receipt_changed"
 except (TypeError,ValueError):return None,"malformed_role_receipt"
 if receipt.get("schema")!=SCHEMA or receipt.get("status")!="addressed":return None,"role_not_addressed"
 if not rev(receipt.get("authority_revision"))or receipt["authority_revision"]!=authority.authority_revision:return None,"stale_authority_revision"
 role=receipt.get("destination_role");q=receipt.get("query_raw")
 if role not in ROLES or type(q)is not str or not q:return None,"invalid_role_query"
 if not authority.valid_grant(grant,q,role):return None,"no_expression_authority"
 candidates=receipt.get("candidates");e=receipt.get("evidence")
 if type(candidates)is not list or not 0<len(candidates)<=MAX_OCC or type(e)is not dict:return None,"missing_candidate_authority"
 for name in("query_chart_sources","edit_rule_sources","grounding_sources"):
  v=e.get(name)
  if type(v)is not list or any(not typed_id(x)or x not in authority.sources for x in v):return None,"unbound_chart_source"
 if not e["query_chart_sources"]or not e["grounding_sources"]:return None,"insufficient_source_authority"
 seen=set();rows=[]
 for rec in candidates:
  if type(rec)is not dict:return None,"invalid_occurrence"
  key=rec.get("occurrence_id")
  if not typed_id(key)or key in seen or key not in authority.occurrences:return None,"unbound_occurrence"
  seen.add(key);o=authority.occurrences[key]
  try:
   # Exact source id, revision, context, chart anchor, direction and byte span binding.
   if canonical(rec)!=canonical(o.evidence()):return None,"occurrence_authority_changed"
  except (TypeError,ValueError):return None,"malformed_occurrence"
  rows.append(o)
 if len({o.anchor_id for o in rows})!=1 or len({direction_sha(o.direction)for o in rows})!=1:return None,"destination_conflict"
 if "occurrence_sources" not in e or "event_chart_sources" not in e:return None,"missing_occurrence_chart_provenance"
 if "occurrence_sources" in e:
  v=e["occurrence_sources"]
  if type(v)is not list or any(type(x)is not list or len(x)!=2 or not typed_id(x[0])or not rev(x[1])or x[0]not in authority.sources or authority.sources[x[0]].revision!=x[1]for x in v):return None,"stale_occurrence_source"
  if not {(o.source_id,o.revision)for o in rows}<=set(tuple(x)for x in v):return None,"occurrence_not_grounded"
 for name in("event_chart_sources",):
  if name in e and (type(e[name])is not list or not e[name]or any(not typed_id(x)or x not in authority.sources for x in e[name])):return None,"unbound_event_chart"
 return (role,rows[0].anchor_id,rows[0].direction,tuple(sorted(seen)),frozenset((o.source_id,o.revision,o.context_id)for o in rows)),"addressed"
def plan(base,position,prefix_count,receipt,current,authority,grant,calibration,*,owner_sha,runtime_sha,scope,arm="aligned",opposite=None):
 """First distribution proposal only. No target, logits, token IDs, EOS rule, writer, or native state."""
 require(isinstance(base,np.ndarray)and base.dtype==np.dtype(np.float32)and base.shape==(DNATIVE,),"exact native FP32 base query required")
 unit(base,DNATIVE)
 require(type(position)is int and position>=0 and type(prefix_count)is int and prefix_count>=0,"native distribution chronology")
 def skip(status):return Proposal(frozen(base),False,status)
 if arm not in("stock","aligned","sham","opposite"):raise ValueError("unrecognized control")
 if arm=="stock":return skip("stock")
 if position!=0 or prefix_count!=0:return skip("native_continuation")
 if not isinstance(authority,Authority)or not isinstance(calibration,Calibration):return skip("unqualified_bridge")
 proof,status=addressed(receipt,current,authority,grant)
 if proof is None:return skip(status)
 role,anchor,direction,occ,sources=proof
 try:
  v=calibration.project(anchor,direction,owner_sha,runtime_sha,scope)
 except ValueError:return skip("unqualified_alignment")
 q=unit(base,DNATIVE);d=v-(q@v)*q
 if float(np.linalg.norm(d))<=1e-8:return skip("no_role_residual")
 d=unit(d,DNATIVE)
 if arm=="sham":
  z=np.sin(np.arange(DNATIVE,dtype=np.float64)+.731);z-=float(z@q)*q;z-=float(z@d)*d
  if np.linalg.norm(z)<=1e-8:return skip("degenerate_sham")
  d=unit(z,DNATIVE)
 elif arm=="opposite":
  if type(opposite)is not tuple or len(opposite)!=3:return skip("missing_opposite_authority")
  other,_,othergrant=opposite
  otherproof,why=addressed(other,opposite[1],authority,othergrant)
  if otherproof is None:return skip("opposite_"+why)
  r2,a2,d2,o2,s2=otherproof
  if r2==role or a2==anchor or s2!=sources:return skip("unmatched_opposite_role")
  try:v2=calibration.project(a2,d2,owner_sha,runtime_sha,scope)
  except ValueError:return skip("unqualified_opposite_alignment")
  d2=v2-(q@v2)*q
  if np.linalg.norm(d2)<=1e-8:return skip("no_opposite_residual")
  d=unit(d2,DNATIVE);role,anchor,occ=r2,a2,o2
 norm=float(np.linalg.norm(base.astype(np.float64)))
 out=np.asarray(norm*(math.cos(ANGLE)*q+math.sin(ANGLE)*d),dtype=np.float32)
 # Native first q is float32; preserve represented magnitude within explicit tolerance.
 n=float(np.linalg.norm(out.astype(np.float64)));cos=float(unit(out,DNATIVE)@q)
 require(abs(n-norm)<=max(1e-7,1e-6*norm)and abs(cos-math.cos(ANGLE))<=1e-6,"represented proposal geometry")
 return Proposal(frozen(out),not np.array_equal(out,base),arm,role,anchor,occ,ANGLE,scope)
def fixture(dim=16):
 owner="1"*64;runtime="2"*64;ctx="scene";names=("Ada","red","book")
 dirs=np.eye(dim)[:3];native=np.eye(DNATIVE)[:3]
 train=[];verify=[]
 for j in range(3):
  for c in range(3):
   q=native[j]+.015*np.eye(DNATIVE)[10+c]
   o=Observation(f"obs-{j}-{c}",f"a{j}",f"lex-{j}-{c}",1,f"context-{c}",tuple(map(float,dirs[j])),tuple(q),query_sha(q),owner,runtime,"synthetic_fixture")
   (train if c<2 else verify).append(o)
 cal=Calibration.fit(train,verify,scope="synthetic_fixture")
 raw="Ada red book".encode();q1="color of Ada";q2="object of Ada"
 src=[Source("fact",1,raw),Source("chart",1,b"chart"),Source("q1",1,q1.encode()),Source("q2",1,q2.encode())]
 oo=[Occurrence(f"o{j}","fact",1,ctx,f"a{j}",tuple(map(float,dirs[j])),(name,raw.index(name.encode()),raw.index(name.encode())+len(name.encode())))for j,name in enumerate(names)]
 auth=Authority(src,oo,ctx,7)
 def rec(role,j,q):
  return {"schema":SCHEMA,"authority_revision":7,"query_raw":q,"status":"addressed","destination_role":role,"candidates":[oo[j].evidence()],"evidence":{"query_chart_sources":["chart"],"edit_rule_sources":[],"grounding_sources":["chart"],"occurrence_sources":[["fact",1]],"event_chart_sources":["fact"]}}
 r1,r2=rec("r1",1,q1),rec("r2",2,q2)
 g1=ExpressionGrant(q1,"r1",ctx,"q1",1,(q1,0,len(q1.encode())))
 g2=ExpressionGrant(q2,"r2",ctx,"q2",1,(q2,0,len(q2.encode())))
 base=(np.eye(DNATIVE)[7]*2.).astype(np.float32)
 return base,r1,r2,g1,g2,auth,cal,owner,runtime,train,verify
def selftest():
 import copy
 b,r1,r2,g1,g2,a,c,o,rt,tr,vr=fixture();checks=0
 def p(receipt=r1,current=r1,grant=g1,arm="aligned",pos=0,prefix_count=0,owner=o,scope="synthetic_fixture",opposite=None):
  return plan(b,pos,prefix_count,receipt,current,a,grant,c,owner_sha=owner,runtime_sha=rt,scope=scope,arm=arm,opposite=opposite)
 for q in (p(),p(arm="sham"),p(arm="opposite",opposite=(r2,r2,g2))):
  require(q.changed and abs(np.linalg.norm(q.query)-np.linalg.norm(b))<1e-6 and abs(float(unit(q.query,DNATIVE)@unit(b,DNATIVE))-math.cos(ANGLE))<1e-6,"matched angle");checks+=1
 aligned,sham,opp=p(),p(arm="sham"),p(arm="opposite",opposite=(r2,r2,g2))
 q=unit(b,DNATIVE);d=unit(aligned.query,DNATIVE)-math.cos(ANGLE)*q;s=unit(sham.query,DNATIVE)-math.cos(ANGLE)*q
 require(abs(float(d@s))<1e-6 and opp.anchor_id!=aligned.anchor_id,"orthogonal sham/opposite actual role");checks+=1
 negatives=[p(arm="stock"),p(pos=1,prefix_count=1),p(grant=None),p(owner="3"*64),p(scope="native_readonly"),p(arm="opposite"),p(arm="opposite",opposite=(r1,r1,g1))]
 for key,value in(("status","ambiguous"),("destination_role",None),("query_raw","unsupported"),("authority_revision",8)):
  z=copy.deepcopy(r1);z[key]=value;negatives.append(p(receipt=z,current=z))
 z=copy.deepcopy(r1);z["candidates"][0]["revision"]=2;negatives.append(p(receipt=z,current=z))
 z=copy.deepcopy(r1);z["candidates"][0]["source_span"]["byte_start"]=0;negatives.append(p(receipt=z,current=z))
 z=copy.deepcopy(r1);z["candidates"][0]["direction"][0]=.1;negatives.append(p(receipt=z,current=z))
 z=copy.deepcopy(r1);z["evidence"]["grounding_sources"]=["alien"];negatives.append(p(receipt=z,current=z))
 z=copy.deepcopy(r1);z["candidates"].append(copy.deepcopy(r2["candidates"][0]));negatives.append(p(receipt=z,current=z))
 z=copy.deepcopy(r1);z["status"]="conflict";negatives.append(p(current=z))
 z=copy.deepcopy(r1);z["candidates"].append(copy.deepcopy(z["candidates"][0]));negatives.append(p(receipt=z,current=z))
 for q in negatives:require(not q.changed and q.query.tobytes()==b.tobytes(),"exact stock fallback");checks+=1
 # Context verification is independent of observed training source; fail closed.
 try:Calibration.fit(tr,vr+[tr[0]],scope="synthetic_fixture")
 except ValueError:checks+=1
 else:raise AssertionError("reused source accepted")
 bad=list(vr);v=bad[1];qq=np.eye(DNATIVE,dtype=np.float32)[30]
 bad[1]=Observation(v.observation_id,v.anchor_id,v.source_id,v.revision,v.context_id,v.direction,tuple(qq),query_sha(qq),v.owner_sha256,v.runtime_sha256,v.origin)
 c2=Calibration.fit(tr,bad,scope="synthetic_fixture")
 x=plan(b,0,0,r1,r1,a,g1,c2,owner_sha=o,runtime_sha=rt,scope="synthetic_fixture")
 require(not x.changed and x.status=="unqualified_alignment","independent verification negative");checks+=1
 require(not np.shares_memory(aligned.query,b)and not aligned.query.flags.writeable,"immutable proposal");checks+=1
 b64,r64,_,g64,_,a64,c64,o64,rt64,_,_=fixture(64)
 z=plan(b64,0,0,r64,r64,a64,g64,c64,owner_sha=o64,runtime_sha=rt64,scope="synthetic_fixture");require(z.changed and c64.chart_dim==64,"explicit64D paired alignment");checks+=1
 z=plan(b64,0,0,r64,r64,a64,g64,c,owner_sha=o64,runtime_sha=rt64,scope="synthetic_fixture");require(not z.changed,"16D calibration cannot silently serve64D");checks+=1
 print(json.dumps({"selftest":"PASS","checks":checks,"scope":"synthetic_fixture","native_executed":False,"aligned_status":aligned.status,"angle_deg":15.,"calibration_rank":c.rank},sort_keys=True))
if __name__=="__main__":
 if sys.argv[1:]!=["--selftest"]:raise SystemExit("use --selftest")
 selftest()
