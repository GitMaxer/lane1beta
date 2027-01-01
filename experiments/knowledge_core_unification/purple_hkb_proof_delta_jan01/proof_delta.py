"""Lossless incremental transport between verified HKB proof generations.

Delta reuses only structurally unchanged descriptors after reindexing dependency
references. Receiver MUST verify reconstructed new complete source generation.
A self-consistent delta is never a certificate of source truth.
"""
from dataclasses import dataclass,field,asdict
from hashlib import sha256
from proof_wire import (Limits,TABLES,CAP,VERSION as WIRE_VERSION,pack,unpack,parsed,verify_live,encode,require,shape,fields,integer,digest)
VERSION='hkb.proof_delta.v1'
DEFAULTS={'max_probes':4096,'max_paths':256,'max_edges':8192,'max_cues':256}

def sha(raw):return sha256(raw).hexdigest()
def request_pin(requests,**budgets):
 require(set(budgets)<=set(DEFAULTS),'explicit query budget only')
 merged=DEFAULTS|budgets
 for v in merged.values():integer(v,1,16384)
 return sha(encode([[asdict(r) for r in requests],merged]))

def meta(p,raw):
 return {k:p[k] for k in ('owner','epoch','generation','query_sha','wire_sha')}|{'compact_sha':sha(raw)}

def snapshots(base,new):
 require(base['version']==new['version']==WIRE_VERSION and base['status']==new['status']=='complete','complete prior/new wire only')
 require(base['owner']==new['owner'] and base['epoch']<new['epoch'],'monotone same-owner generation')
 require(len(base['outcomes'])==len(new['outcomes']),'same request count')

class MissingRef(Exception):pass

def remap_row(kind,row,maps,names):
 """Reindex old row to new previously produced dependencies, or fail closed."""
 def ref(table,i):
  if i not in maps[table]:raise MissingRef
  return maps[table][i]
 def refs(table,seq):return [ref(table,i) for i in seq]
 if kind in ('names','hashes'):return row
 if kind=='addresses':return [ref('names',row[0]),ref('names',row[1]),row[2],*refs('names',row[3:])]
 if kind=='pins':return [ref('names',row[0]),row[1],ref('names',row[2]),ref('hashes',row[3]),ref('hashes',row[4])]
 if kind=='proofs':return refs('pins',row)
 if kind=='scopes':return [ref('names',row[0]),ref('names',row[1]),row[2],*refs('names',row[3:])]
 if kind=='edges':return [ref('addresses',row[0]),ref('names',row[1]),ref('names',row[2]),ref('proofs',row[3]),ref('hashes',row[4]),ref('names',row[5])]
 if kind=='probes':return [ref('addresses',row[0]),ref('names',row[1]),refs('edges',row[2]),ref('proofs',row[3]),refs('names',row[4])]
 if kind=='cues':return [ref('names',row[0]),None if row[1] is None else ref('addresses',row[1]),[[ref('addresses',r[0]),r[1],r[2],ref('proofs',r[3])] for r in row[2]],row[3],row[4],row[5],refs('scopes',row[6])]
 if kind=='routes':return [ref('names',row[0]),refs('edges',row[1])]
 if kind=='outcomes':
  def path(p):
   status=names[p[1]];reason=p[2]
   if status=='complete':r=[]
   elif status=='unresolved':r=[reason[0],ref('names',reason[1])]+([ref('probes',reason[2])] if len(reason)==3 else [])
   elif status=='cue_excluded':r=[[r[0],ref('names',r[1])] for r in reason]
   else:raise MissingRef
   return [ref('routes',p[0]),ref('names',p[1]),r]
  return [ref('names',row[0]),None if row[1] is None else refs('names',row[1]),*[ [path(p) for p in row[i]] for i in (2,3,4)], [None if i is None else ref('cues',i) for i in row[5]] ]
 raise MissingRef

def compress_rows(rows):
 """Canonical run records for contiguous retained base rows, not compression."""
 out=[];i=0
 while i<len(rows):
  x=rows[i]
  if type(x)is not int:out.append(x);i+=1;continue
  j=i+1
  while j<len(rows) and type(rows[j])is int and rows[j]==x+(j-i):j+=1
  run={'reuse':[x,j-i]}
  if j-i>=2 and len(encode(run))<len(encode(rows[i:j]))-2:out.append(run)
  else:out.extend(rows[i:j])
  i=j
 return out

def expand_rows(rows,cap):
 shape(rows,cap=cap);out=[]
 for x in rows:
  if type(x)is dict:
   fields(x,{'reuse'});r=shape(x['reuse'],2);start=integer(r[0],0,cap-1);count=integer(r[1],1,cap);require(len(out)+count<=cap and start+count<=cap,'reuse run limit');out.extend(range(start,start+count))
  else:out.append(x);require(len(out)<=cap,'expanded row budget')
 return out

def _build(base_raw,new_raw,b,n,pin,limits):
 snapshots(b,n);digest(pin);maps={};changes={}
 for k in TABLES:
  old=b['tables'][k];new=n['tables'][k];eligible={}
  for i,row in enumerate(old):
   try:r=remap_row(k,row,maps,b['tables']['names'])
   except MissingRef:continue
   key=encode(r);require(key not in eligible,'nonunique old remap');eligible[key]=i
  rows=[];mapping={}
  for j,row in enumerate(new):
   i=eligible.get(encode(row))
   if i is None:rows.append(row)
   else:rows.append(i);mapping[i]=j
  maps[k]=mapping;changes[k]={'rows':compress_rows(rows),'removed':[i for i in range(len(old)) if i not in mapping]}
 # Same ordered request set; outcome refs can be reused only at the identical
 # request position. Literal if any reachable evidence/cue pointer changed.
 out=[];affected=[]
 for i,(old,row) in enumerate(zip(b['outcomes'],n['outcomes'])):
  try:identical=encode(remap_row('outcomes',old,maps,b['tables']['names']))==encode(row)
  except MissingRef:identical=False
  if identical:out.append(i)
  else:out.append(row);affected.append(i)
 header={k:v for k,v in n.items() if k not in ('tables','outcomes')}
 payload={'version':VERSION,'base':meta(b,base_raw),'next':meta(n,new_raw),'request_pin':pin,'header':header,'tables':changes,'outcomes':compress_rows(out),'affected_outcomes':affected,'source_authority':False,'execution_permitted':False}
 raw=encode(payload);require(len(raw)<=limits.packet_bytes,'delta packet budget');return raw

def make_delta(base_raw,new_raw,pin,limits=Limits()):
 """Both complete snapshots structurally validated; not source-authenticated."""
 # Old snapshot becomes evidence history only, never treated as current fact.
 unpack(base_raw,limits);unpack(new_raw,limits)
 return _build(base_raw,new_raw,parsed(base_raw,limits.packet_bytes),parsed(new_raw,limits.packet_bytes),pin,limits)

def apply_delta(base_raw,raw,pin,limits=Limits()):
 """Exact compact reconstruction; bytes still untrusted until verify_delta."""
 try:return _apply(base_raw,raw,pin,limits)
 except (ValueError,TypeError,KeyError,IndexError,RecursionError,OverflowError,MissingRef) as e:raise ValueError('invalid proof delta') from e

def _apply(base_raw,raw,pin,limits):
 require(type(base_raw)is bytes,'missing base snapshot');unpack(base_raw,limits);b=parsed(base_raw,limits.packet_bytes);d=parsed(raw,limits.packet_bytes)
 fields(d,{'version','base','next','request_pin','header','tables','outcomes','affected_outcomes','source_authority','execution_permitted'});require(d['version']==VERSION and d['source_authority'] is False and d['execution_permitted'] is False,'no authority');require(d['base']==meta(b,base_raw) and d['request_pin']==digest(pin),'base/request pin mismatch')
 header=d['header'];fields(header,{k for k in b if k not in ('tables','outcomes')});require(header['owner']==b['owner'] and integer(header['epoch'])>b['epoch'] and bool(digest(header['generation'])),'monotone epoch')
 changes=d['tables'];fields(changes,TABLES);maps={};new={}
 for k in TABLES:
  x=changes[k];fields(x,{'rows','removed'});rows=expand_rows(x['rows'],CAP[k]);old=b['tables'][k];mapping={};result=[]
  for j,row in enumerate(rows):
   if type(row)is int:
    i=integer(row,0,len(old)-1);require(i not in mapping,'duplicate old row reuse');mapping[i]=j;result.append(remap_row(k,old[i],maps,b['tables']['names']))
   else:
    require(type(row) is str if k in ('names','hashes') else type(row)is list,'typed literal row');result.append(row)
  require(x['removed']==[i for i in range(len(old)) if i not in mapping] and all(type(i)is int for i in x['removed']),'removed row manifest');maps[k]=mapping;new[k]=result
 out=[];affected=[]
 for i,row in enumerate(shape(expand_rows(d['outcomes'],limits.outcomes),n=len(b['outcomes']),cap=limits.outcomes)):
  if type(row)is int:
   require(row==i,'reordered request reuse');out.append(remap_row('outcomes',b['outcomes'][i],maps,b['tables']['names']))
  else:require(type(row)is list,'typed outcome literal');out.append(row);affected.append(i)
 require(d['affected_outcomes']==affected and all(type(i)is int for i in d['affected_outcomes']),'affected outcome manifest')
 reconstructed=encode(header|{'tables':new,'outcomes':out});require(len(reconstructed)<=limits.packet_bytes,'new compact budget');n=parsed(reconstructed,limits.packet_bytes);require(d['next']==meta(n,reconstructed),'new compact pin mismatch');snapshots(b,n)
 unpack(reconstructed,limits)
 require(_build(base_raw,reconstructed,b,n,pin,limits)==raw,'noncanonical or hidden delta row')
 return reconstructed

@dataclass(frozen=True)
class StoredBase:
 """Locally trusted prior verified snapshot; not a current factual view."""
 raw:bytes
 request_pin:str
 owner:str
 epoch:int
 generation:str
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

@dataclass(frozen=True)
class DeltaVerification:
 status:str
 next_base:StoredBase|None=None
 canonical:bytes|None=None
 source_authority:bool=field(default=False,init=False)
 execution_permitted:bool=field(default=False,init=False)

def store_base(raw,session,requests,limits=Limits(),**budgets):
 """Capture prior/current base only after complete trusted live verification."""
 try:
  p=parsed(raw,limits.packet_bytes);require(type(p)is dict,'typed base envelope')
  v=verify_live(raw,session,requests,limits,**budgets)
 except (ValueError,TypeError,KeyError,IndexError,RecursionError,OverflowError,AttributeError):return DeltaVerification('invalid')
 if v.status!='verified_candidate_read':return DeltaVerification(v.status)
 m=parsed(raw,limits.packet_bytes);return DeltaVerification('verified_candidate_base',StoredBase(raw,request_pin(requests,**budgets),m['owner'],m['epoch'],m['generation']),v.canonical)

def verify_delta(base,raw,session,requests,limits=Limits(),**budgets):
 """Trusted receiver owns base storage; newly reconstructed source MUST re-read."""
 if session.live():return DeltaVerification(session.live())
 if type(base)is not StoredBase:return DeltaVerification('missing_base')
 try:
  pin=request_pin(requests,**budgets)
  if pin!=base.request_pin:return DeltaVerification('wrong_request')
  if base.owner!=session.body._owner.namespace:return DeltaVerification('foreign')
  d=parsed(raw,limits.packet_bytes);require(type(d)is dict and type(d.get('next'))is dict,'typed delta envelope');n=d['next']
  if n.get('owner')!=session.body._owner.namespace:return DeltaVerification('foreign')
  if n.get('epoch')!=session.epoch or n.get('generation')!=session.generation or base.epoch>=session.epoch:return DeltaVerification('stale')
  old=parsed(base.raw,limits.packet_bytes);require(meta(old,base.raw)['epoch']==base.epoch and old['generation']==base.generation and old['owner']==base.owner,'stored base binding')
  new=apply_delta(base.raw,raw,pin,limits)
  # Recompute complete source result under actual current trusted session.
  # Current pin validity alone would not detect omitted alternatives.
  v=verify_live(new,session,requests,limits,**budgets)
  if v.status!='verified_candidate_read':return DeltaVerification(v.status)
  return DeltaVerification('verified_candidate_delta',StoredBase(new,pin,n['owner'],n['epoch'],n['generation']),v.canonical)
 except (ValueError,TypeError,KeyError,IndexError,RecursionError,OverflowError):return DeltaVerification('invalid')
