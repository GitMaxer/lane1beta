"""Lossless typed reference envelope for actual HKB recursive candidate results.

Structural decoding is not factual authority. A live receiver must independently
recompute the complete expected source result, not accept a self-consistent hash.
"""
from dataclasses import dataclass,field
from hashlib import sha256
import json,math,re
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require,name

VERSION='hkb.proof_wire.v1'
OLD_KEYS={'computed','requested','cue_builds','cue_uses','source_postings','status','epoch','generation','query_sha','outcomes','probes','edges','cue_table'}
TABLES=('names','hashes','addresses','pins','proofs','scopes','edges','probes','cues','routes')
CAP={'names':32768,'hashes':32768,'addresses':8192,'pins':16384,'proofs':16384,'scopes':1024,'edges':8192,'probes':8192,'cues':256,'routes':32768}
HEX=re.compile(r'^[0-9a-f]{64}$')
@dataclass(frozen=True)
class Limits:
 packet_bytes:int=4*1024*1024
 expanded_bytes:int=16*1024*1024
 outcomes:int=1024
 paths:int=32768
 candidate_rows:int=16384
 pin_refs:int=131072
 def __post_init__(self):
  require(all(type(v)is int and 1<=v<=64*1024*1024 for v in vars(self).values()),'bounded codec limits')

def fail(msg):raise ValueError(msg)
def shape(x,n=None,cap=None):
 require(type(x)is list and (n is None or len(x)==n) and (cap is None or len(x)<=cap),'array shape/budget');return x
def fields(x,k):require(type(x)is dict and set(x)==set(k),'exact schema');return x
def integer(x,lo=0,hi=2**53-1):require(type(x)is int and lo<=x<=hi,'bounded integer');return x
def symbol(x):require(type(x)is str and 0<len(x)<=256 and not any(ord(c)<32 for c in x),'typed symbol');return x
def digest(x):require(type(x)is str and HEX.fullmatch(x) is not None,'SHA256');return x
def real(x,lo=-1.,hi=1.):require(type(x) in (float,int) and math.isfinite(x) and lo<=x<=hi,'finite metric');return x
# Exact current paired distance is <=1 plus missing-coverage penalty <=.5.
# Preserve the entire valid numeric domain, including extreme sparse masks.
def nullable(x,lo=-1.5,hi=1.5):return None if x is None else real(x,lo,hi)
def h(x):return sha256(encode(x)).hexdigest()
def parsed(raw,cap):
 try:
  # HKB strict duplicate-key parser plus no nonfinite values through canonical bytes.
  x=decode(raw,limit=cap);require(encode(x)==raw,'noncanonical or nonfinite packet');return x
 except (TypeError,ValueError,RecursionError,OverflowError,UnicodeError) as e:raise ValueError('invalid canonical packet') from e

def count_shape(shape_map):
 for k,v in shape_map.items():shape(v,cap=CAP[k])

class Intern:
 def __init__(self,limits):self.rows={k:[] for k in TABLES};self.maps={k:{} for k in TABLES};self.limits=limits;self.pin_refs=0
 def put(self,table,row):
  key=encode(row);where=self.maps[table]
  if key not in where:
   require(len(where)<CAP[table],f'{table} budget');where[key]=len(where);self.rows[table].append(row)
  return where[key]
 def text(self,x):return self.put('names',symbol(x))
 def sha(self,x):return self.put('hashes',digest(x))
 def addr(self,a):
  shape(a,7);return self.put('addresses',[self.text(a[0]),self.text(a[1]),integer(a[2]),*[self.text(z) for z in a[3:]]])
 def pin(self,p):
  shape(p,5);return self.put('pins',[self.text(p[0]),integer(p[1]),self.text(p[2]),self.sha(p[3]),self.sha(p[4])])
 def proof(self,p):
  shape(p,cap=128);self.pin_refs+=len(p);require(self.pin_refs<=self.limits.pin_refs,'pin reference budget');require(len({encode(z) for z in p})==len(p),'duplicate proof pin');return self.put('proofs',[self.pin(z) for z in p])
 def scope(self,s):
  shape(s,4);loc=shape(s[0],3);return self.put('scopes',[self.text(loc[0]),self.text(loc[1]),integer(loc[2]),*[self.text(z) for z in s[1:]]])

def pack(old,owner,limits=Limits()):
 """Encode canonical old JSON object with explicit owner label; no source trust."""
 fields(old,OLD_KEYS);symbol(owner);require(len(encode(old))<=limits.expanded_bytes,'expanded input budget');t=Intern(limits);edgeix={};probeix={};cueix={}
 headers={k:old[k] for k in ('computed','requested','cue_builds','cue_uses','source_postings')}
 for k,v in headers.items():integer(v)
 # Preserve original sorted edge/probe order and canonical cue hash order.
 for e in shape(old['edges'],cap=CAP['edges']):
  fields(e,{'id','key','target','event','pins','query_sha','mode'});id=digest(e['id']);require(id not in edgeix and h({k:v for k,v in e.items() if k!='id'})==id,'edge ID integrity')
  r=[t.addr(e['key']),t.text(e['target']),t.text(e['event']),t.proof(e['pins']),t.sha(e['query_sha']),t.text(e['mode'])];edgeix[id]=t.put('edges',r)
 require(len(edgeix)==len(t.rows['edges']),'duplicate edge')
 for p in shape(old['probes'],cap=CAP['probes']):
  fields(p,{'id','key','status','edges','pins','events'});id=digest(p['id']);require(id not in probeix and h([p['key'],p['status'],p['edges'],p['pins'],p['events']])==id,'probe ID integrity')
  refs=[edgeix[z] if z in edgeix else fail('unknown edge ID') for z in shape(p['edges'],cap=128)];require(len(refs)==len(set(refs)),'duplicate probe edge')
  r=[t.addr(p['key']),t.text(p['status']),refs,t.proof(p['pins']),[t.text(z) for z in shape(p['events'],cap=128)]];probeix[id]=t.put('probes',r)
 require(len(probeix)==len(t.rows['probes']),'duplicate probe')
 total_candidates=0
 require(type(old['cue_table'])is dict and len(old['cue_table'])<=CAP['cues'],'cue table budget')
 for cid,c in sorted(old['cue_table'].items()):
  fields(c,{'status','winner','candidates','score','margin','context_gap','scope'});require(digest(cid)==h(c),'cue ID integrity');rows=[];seen=set()
  for x in shape(c['candidates'],cap=2048):
   shape(x,4);a=t.addr(x[0]);require(a not in seen,'duplicate cue address');seen.add(a);rows.append([a,real(x[1],0.,1.5),real(x[2],0.,1.),t.proof(x[3])])
  total_candidates+=len(rows);require(total_candidates<=limits.candidate_rows,'candidate budget')
  r=[t.text(c['status']),None if c['winner'] is None else t.addr(c['winner']),rows,nullable(c['score'],0.),nullable(c['margin'],0.),nullable(c['context_gap']),[t.scope(z) for z in shape(c['scope'],cap=32)]];cueix[cid]=t.put('cues',r)
 require(len(cueix)==len(t.rows['cues']),'duplicate cue')
 path_count=0;outcomes=[]
 def path(p):
  nonlocal path_count
  path_count+=1;require(path_count<=limits.paths,'path budget');fields(p,{'nodes','edges','keys','status','reason'})
  nodes=shape(p['nodes'],cap=5);es=shape(p['edges'],cap=4);ks=shape(p['keys'],cap=4);require(len(nodes)==len(es)+1 and len(ks)==len(es),'path depth')
  # Reconstruct nodes+keys exactly from edge DAG; never redundant/swap silently.
  for i,eid in enumerate(es):
   require(eid in edgeix,'unknown path edge');e=old['edges'][edgeix[eid]];require(e['key']==ks[i] and e['key'][5]==nodes[i] and e['target']==nodes[i+1],'path/edge mismatch')
  route=t.put('routes',[t.text(nodes[0]),[edgeix[e] for e in es]])
  status=p['status'];reason=p['reason'];require(status in ('complete','unresolved','cue_excluded'),'typed path status')
  if status=='complete':require(reason==[],'complete reason');r=[]
  elif status=='unresolved':
   shape(reason);require(len(reason) in (2,3),'unresolved reason');r=[integer(reason[0],0,3),t.text(reason[1])]
   if len(reason)==3:require(reason[2] in probeix,'missing failure probe');r.append(probeix[reason[2]])
  else:r=[[integer(z[0],0,3),t.text(z[1])] for z in (shape(z,2) for z in shape(reason,cap=8))]
  return [route,t.text(status),r]
 for o in shape(old['outcomes'],cap=limits.outcomes):
  fields(o,{'status','proposal','completed','unresolved','excluded','cue_certificates'})
  out=[t.text(o['status']),None if o['proposal'] is None else [t.text(x) for x in shape(o['proposal'],cap=5)]]
  out.extend([[path(x) for x in shape(o[k],cap=1024)] for k in ('completed','unresolved','excluded')]);out.append([None if x is None else cueix[x] if x in cueix else fail('unknown cue ID') for x in shape(o['cue_certificates'],cap=4)]);outcomes.append(out)
 payload={'version':VERSION,'owner':owner,'epoch':integer(old['epoch']),'generation':digest(old['generation']),'query_sha':digest(old['query_sha']),'status':symbol(old['status']),'telemetry':headers,'tables':t.rows,'outcomes':outcomes,'wire_sha':h(old),'source_authority':False,'execution_permitted':False}
 raw=encode(payload);require(len(raw)<=limits.packet_bytes,'packet budget');return raw

def unpack(raw,limits=Limits()):
 """Strict bounded structural reconstruction; returns exact old bytes, untrusted."""
 try:return _unpack(raw,limits)
 except (ValueError,TypeError,KeyError,IndexError,RecursionError,OverflowError) as e:raise ValueError('invalid proof packet') from e

def _unpack(raw,limits):
 p=parsed(raw,limits.packet_bytes);fields(p,{'version','owner','epoch','generation','query_sha','status','telemetry','tables','outcomes','wire_sha','source_authority','execution_permitted'});require(p['version']==VERSION and p['source_authority'] is False and p['execution_permitted'] is False,'no authority');symbol(p['owner']);integer(p['epoch']);digest(p['generation']);digest(p['query_sha']);digest(p['wire_sha']);symbol(p['status']);fields(p['telemetry'],{'computed','requested','cue_builds','cue_uses','source_postings'});[integer(x) for x in p['telemetry'].values()]
 t=p['tables'];fields(t,TABLES);count_shape(t)
 for k,rows in t.items():require(len({encode(row) for row in rows})==len(rows),f'duplicate {k}')
 names=[symbol(s) for s in t['names']];hashes=[digest(s) for s in t['hashes']]
 def get(rows,i):return rows[integer(i,0,len(rows)-1)]
 def txt(i):return get(names,i)
 def sha(i):return get(hashes,i)
 addresses=[]
 for a in t['addresses']:
  shape(a,7);addresses.append([txt(a[0]),txt(a[1]),integer(a[2]),*[txt(z) for z in a[3:]]])
 def addr(i):return get(addresses,i)
 pins=[]
 for z in t['pins']:
  shape(z,5);pins.append([txt(z[0]),integer(z[1]),txt(z[2]),sha(z[3]),sha(z[4])])
 proofs=[]
 for r in t['proofs']:
  shape(r,cap=128);require(len(set(r))==len(r),'duplicate pin ref');proofs.append([get(pins,i) for i in r])
 pin_count=0;size=0
 def charge(obj):
  nonlocal size
  size+=len(encode(obj));require(size<=limits.expanded_bytes,'expansion budget');return obj
 def proof(i):
  nonlocal pin_count
  r=get(proofs,i);pin_count+=len(r);require(pin_count<=limits.pin_refs,'pin reference budget');return r
 scopes=[]
 for z in t['scopes']:
  shape(z,6);scopes.append([[txt(z[0]),txt(z[1]),integer(z[2])],*[txt(i) for i in z[3:]]])
 edges=[]
 for e in t['edges']:
  shape(e,6);v={'key':addr(e[0]),'target':txt(e[1]),'event':txt(e[2]),'pins':proof(e[3]),'query_sha':sha(e[4]),'mode':txt(e[5])};v['id']=h(v);edges.append(charge(v))
 require(len({e['id'] for e in edges})==len(edges),'duplicate derived edge ID')
 probes=[]
 for q in t['probes']:
  shape(q,5);ids=[get(edges,i)['id'] for i in shape(q[2],cap=128)];require(len(ids)==len(set(ids)),'duplicate edge ref');r={'key':addr(q[0]),'status':txt(q[1]),'edges':ids,'pins':proof(q[3]),'events':[txt(i) for i in shape(q[4],cap=128)]};r['id']=h([r['key'],r['status'],ids,r['pins'],r['events']]);probes.append(charge(r))
 require(len({r['id'] for r in probes})==len(probes),'duplicate derived probe ID')
 cues={};cue_ids=[];candidate_count=0
 for c in t['cues']:
  shape(c,7);rows=[];seen=set()
  for r in shape(c[2],cap=2048):
   shape(r,4);a=addr(r[0]);require(r[0] not in seen,'duplicate candidate ref');seen.add(r[0]);rows.append([a,real(r[1],0.,1.5),real(r[2],0.,1.),proof(r[3])])
  candidate_count+=len(rows);require(candidate_count<=limits.candidate_rows,'candidate budget')
  v={'status':txt(c[0]),'winner':None if c[1] is None else addr(c[1]),'candidates':rows,'score':nullable(c[3],0.),'margin':nullable(c[4],0.),'context_gap':nullable(c[5]),'scope':[get(scopes,i) for i in shape(c[6],cap=32)]};cid=h(v);require(cid not in cues,'duplicate derived cue ID');cues[cid]=charge(v);cue_ids.append(cid)
 routes=[]
 for r in t['routes']:
  shape(r,2);nodes=[txt(r[0])];es=[];keys=[]
  for i in shape(r[1],cap=4):
   e=get(edges,i);require(e['key'][5]==nodes[-1],'route disconnected');nodes.append(e['target']);keys.append(e['key']);es.append(e['id'])
  routes.append((nodes,es,keys))
 paths=0
 def path(x):
  nonlocal paths
  paths+=1;require(paths<=limits.paths,'path budget');shape(x,3);nodes,es,keys=get(routes,x[0]);status=txt(x[1]);r=x[2]
  if status=='complete':require(r==[],'complete reason');reason=[]
  elif status=='unresolved':
   shape(r);require(len(r) in (2,3),'unresolved reason');reason=[integer(r[0],0,3),txt(r[1])]
   if len(r)==3:reason.append(get(probes,r[2])['id'])
  elif status=='cue_excluded':reason=[[integer(z[0],0,3),txt(z[1])] for z in (shape(z,2) for z in shape(r,cap=8))]
  else:fail('typed path status')
  return charge({'nodes':nodes,'edges':es,'keys':keys,'status':status,'reason':reason})
 outcomes=[]
 for o in shape(p['outcomes'],cap=limits.outcomes):
  shape(o,6);v={'status':txt(o[0]),'proposal':None if o[1] is None else [txt(i) for i in shape(o[1],cap=5)],'completed':[path(x) for x in shape(o[2],cap=1024)],'unresolved':[path(x) for x in shape(o[3],cap=1024)],'excluded':[path(x) for x in shape(o[4],cap=1024)],'cue_certificates':[None if i is None else get(cue_ids,i) for i in shape(o[5],cap=4)]};outcomes.append(v)
 # Bound non-path overhead separately before serializing complete reconstruction.
 size+=sum(len(encode({k:v for k,v in o.items() if k not in ('completed','unresolved','excluded')})) for o in outcomes)+128*(len(edges)+len(probes)+len(cues)+len(outcomes))+4096
 require(size<=limits.expanded_bytes,'expanded object budget')
 old=p['telemetry']|{'status':p['status'],'epoch':p['epoch'],'generation':p['generation'],'query_sha':p['query_sha'],'edges':edges,'probes':probes,'outcomes':outcomes,'cue_table':cues};canonical=encode(old)
 require(len(canonical)<=limits.expanded_bytes and sha256(canonical).hexdigest()==p['wire_sha'],'reconstructed wire digest')
 # Repack validates canonical table order, all references, and absence of orphan
 # or duplicate entries. A self-consistent attacker can still modify data and
 # recompute all hashes; only live source recomputation below establishes trust.
 require(pack(old,p['owner'],limits)==raw,'noncanonical dictionary or orphan refs')
 return canonical

def encode_result(result,session,limits=Limits()):
 require(session.live() is None and result.epoch==session.epoch and result.generation==session.generation,'live session generation')
 old=parsed(result.wire(),limits.expanded_bytes);return pack(old,session.body._owner.namespace,limits)

@dataclass(frozen=True)
class Verification:
 status:str
 canonical:bytes|None
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

def verify_live(raw,session,requests,limits=Limits(),**query_limits):
 """Re-read trusted expected owner + complete exact source, never returned pins alone."""
 # Receiver selects trusted session/requests independently of input packet.
 if session.live():return Verification(session.live(),None)
 try:
  p=parsed(raw,limits.packet_bytes)
  if p.get('owner')!=session.body._owner.namespace:return Verification('foreign',None)
  if p.get('epoch')!=session.epoch or p.get('generation')!=session.generation:return Verification('stale',None)
  reconstructed=unpack(raw,limits)
  expected=session.query(requests,**query_limits)
  if session.live():return Verification(session.live(),None)
  # Only full current canonical result may pass; error/budget result never
  # yields a candidate. Telemetry included to preserve exact byte contract.
  if expected.status!='complete' or expected.wire()!=reconstructed:return Verification('mismatch',None)
  return Verification('verified_candidate_read',reconstructed)
 except (ValueError,TypeError,KeyError,IndexError,RecursionError,OverflowError):return Verification('invalid',None)
