"""Exact current source roster snapshot transport; no self-hash authorization."""
from hashlib import sha256
from dataclasses import dataclass
from experiments.knowledge_core_unification.hkb.contract import encode,decode,require
from matrix import MatrixDirectory,safe_matrix
from factor import sha,FACTORS
from safe import EXPECTED_POLICY,refuse
MAX=4<<20;MAX_ROSTER=256;MAX_QUERY=1<<18;MAX_REFS=16384;MAX_DELTA=128;MAX_BATCH=64;MAX_TOTAL_REFS=65536;MAX_EXPANDED=8<<20
SNAP='purple.expert-roster.v2';QUERY='purple.expert-query-ref.v1';DELTA='purple.expert-roster-delta.v1';PINS='purple.expert-pin-table.v1'

def digest(x):return type(x)is str and len(x)==64 and all(c in '0123456789abcdef' for c in x)
def h(raw):return sha256(raw).hexdigest()
def parse(raw,limit):
 require(type(raw)is bytes and 0<len(raw)<=limit,'wire byte budget');x=decode(raw,limit=limit);require(type(x)is dict and encode(x)==raw,'canonical wire');return x

def pin(p):
 require(type(p) in (tuple,list) and len(p)==5 and type(p[0])is str and type(p[1])is int and p[1]>=0 and type(p[2])is str and digest(p[3]) and digest(p[4]),'typed source receipt');return p

def record(row):
 require(type(row) is list and len(row)==3 and type(row[0]) is str and type(row[2])is bool,'descriptor record');proof=row[1];require(type(proof)is list and len(proof)==4 and proof[0]==row[0] and type(proof[1])is str and digest(proof[3]) and type(proof[2])is list and len(proof[2])<=MAX_REFS,'descriptor proof');ps=[encode(pin(p)) for p in proof[2]];require(len(ps)==len(set(ps)),'duplicate source receipt');return row

def lineage_pin(cap):
 # Exact current training/calibration capability state, separately from query
 # owner source epoch and immutable learned policy.
 return sha((cap.pin,sorted((name,body._namespace(),st,reg) for name,(body,st,reg) in cap.states.items()),dict(cap.valid)))

def snapshot_raw(directory,cap):
 cap.current();directory.current();require(cap.pin==EXPECTED_POLICY,'wrong policy');x=dict(version=SNAP,owner=directory.body._namespace(),state=directory.state,policy_sha=cap.pin,lineage_sha=lineage_pin(cap),roster_sha=directory.roster_sha,records={f:[(ident,proof,q) for ident,proof,q in zip(b.ids,b.proofs,b.qualified)] for f,b in directory.blocks.items()},source_authority=False,execution_permitted=False);raw=encode(x);require(len(raw)<=MAX,'snapshot bytes');directory.current();cap.current();return raw

def check_snapshot(raw):
 x=parse(raw,MAX);require(set(x)=={'version','owner','state','policy_sha','lineage_sha','roster_sha','records','source_authority','execution_permitted'} and x['version']==SNAP and x['source_authority'] is False and x['execution_permitted'] is False,'snapshot schema');require(type(x['owner'])is str and type(x['state'])is list and len(x['state'])==3 and type(x['state'][0])is int and x['state'][0]>=0 and digest(x['state'][1]) and digest(x['state'][2]) and x['policy_sha']==EXPECTED_POLICY and digest(x['lineage_sha']) and digest(x['roster_sha']),'snapshot owner/state/policy');require(type(x['records'])is dict and set(x['records'])==set(FACTORS),'factor roster');total=0
 for f,rows in x['records'].items():
  require(type(rows)is list and len(rows)<=MAX_ROSTER,'roster cap');ids=[record(r)[0] for r in rows];require(ids==sorted(set(ids)),'noncanonical or duplicate descriptor');total+=sum(len(r[1][2]) for r in rows)
 require(total<=MAX_REFS,'receipt cap');return x

def request_pin(row,owner,state,policy):return sha((owner,state,policy,row['factor'],row['key'],sha(row['field'].rows),row['pins']))

def ref_from_result(result,row,snap_raw):
 s=check_snapshot(snap_raw);require(result['owner']==s['owner'] and list(result['state'])==s['state'] and encode(result['marker_pins'])==encode(row['pins']) and result['policy_sha']==s['policy_sha'] and result['source_authority']is False and result['execution_permitted']is False,'result source pin');f=result['factor'];require(f==row['factor'] and f in FACTORS,'factor pin');records=s['records'][f];proof=result.get('descriptor_proof');roster=result.get('roster');count=None if proof is None else len(proof);has_roster=roster is not None
 if proof is not None:require(encode(proof)==encode([r[1] for r in records[:count]]) and 0<=count<=len(records),'proof differs from source snapshot')
 if has_roster:require(list(roster)==[r[0] for r in records] and count==len(records),'roster differs from source snapshot')
 frame={k:v for k,v in result.items() if k not in ('descriptor_proof','roster','owner','state','policy_sha','marker_pins','source_authority','execution_permitted')};packet=dict(version=QUERY,snapshot_sha=h(snap_raw),request_sha=request_pin(row,s['owner'],s['state'],s['policy_sha']),factor=f,frame=frame,proof_count=count,has_roster=has_roster,source_authority=False,execution_permitted=False);raw=encode(packet);require(len(raw)<=MAX_QUERY,'query reference budget');return raw

def reference(result,row,directory,cap,snapshot_sha):
 # Fast path over already independently issued immutable source roster. No
 # repeated parse/hash of complete snapshot or serialization of proof tuples.
 directory.current();require(result['owner']==directory.body._namespace() and result['state']==directory.state and result['policy_sha']==cap.pin and result['marker_pins']==row['pins'] and result['source_authority'] is False and result['execution_permitted'] is False,'result source pin');f=result['factor'];require(f==row['factor'] and f in FACTORS,'factor pin');b=directory.blocks[f];proof=result.get('descriptor_proof');roster=result.get('roster');count=None if proof is None else len(proof);has_roster=roster is not None
 if proof is not None:require(proof==b.proofs[:count] and 0<=count<=len(b.ids),'proof differs from issued roster')
 if has_roster:require(roster==b.ids and count==len(b.ids),'roster differs from issued snapshot')
 frame={k:v for k,v in result.items() if k not in ('descriptor_proof','roster','owner','state','policy_sha','marker_pins','source_authority','execution_permitted')};packet=dict(version=QUERY,snapshot_sha=snapshot_sha,request_sha=request_pin(row,result['owner'],result['state'],cap.pin),factor=f,frame=frame,proof_count=count,has_roster=has_roster,source_authority=False,execution_permitted=False);raw=encode(packet);require(len(raw)<=MAX_QUERY,'query reference budget');return raw

class Sender:
 def __init__(self,directory,cap):
  self.directory=directory;self.cap=cap;self.snapshot=snapshot_raw(directory,cap);self.snapshot_sha=h(self.snapshot);self._issued=(directory,self.snapshot,directory.state,lineage_pin(cap))
 def current(self):
  self.directory.current();self.cap.current();require(self._issued[0] is self.directory and self._issued[1] is self.snapshot and self._issued[2]==self.directory.state and self._issued[3]==lineage_pin(self.cap),'stale sender snapshot or training lineage')
 def issue(self,row):
  self.current();out,diag=self.directory.query(row,self.cap.policy,dict(self.cap.valid),'sort');raw=reference(out,row,self.directory,self.cap,self.snapshot_sha);self.current();return raw

def check_query(raw):
 x=parse(raw,MAX_QUERY);require(set(x)=={'version','snapshot_sha','request_sha','factor','frame','proof_count','has_roster','source_authority','execution_permitted'} and x['version']==QUERY and x['source_authority']is False and x['execution_permitted']is False and digest(x['snapshot_sha']) and digest(x['request_sha']) and x['factor'] in FACTORS and type(x['has_roster'])is bool,'query ref schema');require(x['proof_count'] is None or type(x['proof_count'])is int and 0<=x['proof_count']<=MAX_ROSTER,'proof count');require(type(x['frame'])is dict and set(x['frame']) in ({'version','factor','status','winner'},{'version','factor','status','winner','expert_winners'}) and x['frame']['version']=='purple.expert-lineage.v1' and x['frame']['factor']==x['factor'],'result projection schema');require(x['frame']['winner'] is None or type(x['frame']['winner'])is str,'winner type');require(x['frame']['status'] in ('candidate_only','expert_disagreement','no_qualified_expert','support_invalidated','memory_pending','unqualified_marker','unbounded_descriptor_competitor'),'unknown result status');
 if 'expert_winners' in x['frame']:require(type(x['frame']['expert_winners'])is list and len(x['frame']['expert_winners'])==2 and all(v is None or type(v)is str for v in x['frame']['expert_winners']),'expert result schema')
 return x

def reconstruct(raw,snap_raw,row):
 # Structural exact reconstruction ONLY. Never authority or current source check.
 x=check_query(raw);s=check_snapshot(snap_raw);require(x['snapshot_sha']==h(snap_raw) and x['request_sha']==request_pin(row,s['owner'],s['state'],s['policy_sha']) and x['factor']==row['factor'],'snapshot/request reference');records=s['records'][x['factor']];count=x['proof_count'];require(count is None or count<=len(records),'proof prefix');require(not x['has_roster'] or count==len(records),'incomplete roster flag');out=x['frame']|dict(owner=s['owner'],state=s['state'],policy_sha=s['policy_sha'],marker_pins=row['pins'],source_authority=False,execution_permitted=False)
 if count is not None:out['descriptor_proof']=[r[1] for r in records[:count]]
 if x['has_roster']:out['roster']=[r[0] for r in records]
 return encode(out)

@dataclass(frozen=True)
class Verified:
 result:dict
 snapshot_sha:str
 request_sha:str
 source_authority:bool=False
 execution_permitted:bool=False
 def wire(self):return encode(self.result)

class Receiver:
 def __init__(self,body,reg,scope,clock,preds,cap,snap_raw):
  self.body=body;self.reg=reg;self.scope=scope;self.clock=clock;self.preds=tuple(preds);self.cap=cap;self._install(snap_raw)
 def _install(self,raw):
  check_snapshot(raw);self.cap.current();directory=MatrixDirectory(self.body,self.reg,self.scope,self.clock,self.preds);actual=snapshot_raw(directory,self.cap);require(actual==raw,'unverified or stale snapshot source roster');self.directory=directory;self.snapshot=raw;self.snapshot_sha=h(raw);self._issued=(directory,raw,self.snapshot_sha,lineage_pin(self.cap));self.current()
 def current(self):
  self.cap.current();self.directory.current();require(self._issued[0] is self.directory and self._issued[1] is self.snapshot and self._issued[2]==self.snapshot_sha and self._issued[3]==lineage_pin(self.cap),'untrusted receiver snapshot or training lineage')
 def receive(self,raw,row):
  self.current();x=check_query(raw);require(x['snapshot_sha']==self.snapshot_sha,'stale snapshot reference');out,diag=self.directory.query(row,self.cap.policy,dict(self.cap.valid),'sort');expected=reference(out,row,self.directory,self.cap,self.snapshot_sha);require(expected==raw,'exact receiver query mismatch');self.current();return Verified(out,self.snapshot_sha,x['request_sha'])
 def replace(self,new_raw):self._install(new_raw)
 def delta(self,raw):
  # Historical base need not be current (source has advanced), but must be the
  # exact previously independently verified base; target independently reread.
  require(self._issued[0] is self.directory and self._issued[1] is self.snapshot and self._issued[2]==self.snapshot_sha,'unknown base');target=apply_delta(self.snapshot,raw);self._install(target)

def build_delta(base_raw,new_raw):
 a=check_snapshot(base_raw);b=check_snapshot(new_raw);require(a['owner']==b['owner'] and a['policy_sha']==b['policy_sha'] and b['state'][0]>a['state'][0],'delta source transition');changes={};num=0
 for f in FACTORS:
  old={r[0]:r for r in a['records'][f]};new={r[0]:r for r in b['records'][f]};removed=sorted(old.keys()-new.keys());upserts=[v for k,v in sorted(new.items()) if old.get(k)!=v];num+=len(removed)+len(upserts);changes[f]=dict(remove=removed,upsert=upserts)
 require(num<=MAX_DELTA,'delta change budget');target={k:v for k,v in b.items() if k!='records'};raw=encode(dict(version=DELTA,base_sha=h(base_raw),target_sha=h(new_raw),target=target,changes=changes,source_authority=False,execution_permitted=False));require(len(raw)<=MAX,'delta bytes');return raw

def apply_delta(base_raw,raw):
 a=check_snapshot(base_raw);d=parse(raw,MAX);require(set(d)=={'version','base_sha','target_sha','target','changes','source_authority','execution_permitted'} and d['version']==DELTA and d['source_authority']is False and d['execution_permitted']is False and d['base_sha']==h(base_raw) and digest(d['target_sha']) and type(d['target'])is dict and type(d['changes'])is dict and set(d['changes'])==set(FACTORS),'delta schema/base');target=d['target'];require(target['owner']==a['owner'] and target['policy_sha']==a['policy_sha'] and target['state'][0]>a['state'][0],'delta source/epoch');out={};count=0
 for f in FACTORS:
  t={r[0]:r for r in a['records'][f]};change=d['changes'][f];require(type(change)is dict and set(change)=={'remove','upsert'} and type(change['remove'])is list and type(change['upsert'])is list,'delta edits');removed=change['remove'];require(removed==sorted(set(removed)) and all(k in t for k in removed),'invalid removal');up=change['upsert'];ids=[record(r)[0] for r in up];require(ids==sorted(set(ids)) and not set(ids)&set(removed),'duplicate edit');count+=len(removed)+len(up)
  for k in removed:del t[k]
  for r in up:require(t.get(r[0])!=r,'redundant upsert');t[r[0]]=r
  out[f]=[t[k] for k in sorted(t)]
 require(count<=MAX_DELTA,'delta budget');result=encode(target|{'records':out});require(h(result)==d['target_sha'],'target digest');check_snapshot(result);require(build_delta(base_raw,result)==raw,'noncanonical delta');return result

def pin_table_pack(frames):
 # Wave9 typed receipt interning adapted to this exact schema; batch strong
 # baseline shares identical descriptor receipts across all frames.
 require(type(frames) in (list,tuple) and 0<len(frames)<=MAX_BATCH and sum(map(len,frames))<=MAX_EXPANDED,'expanded frame cap');table=[];seen={};out=[];total=0
 for raw in frames:
  x=parse(raw,MAX);require(x.get('source_authority')is False and x.get('execution_permitted')is False,'frame authority');
  def refs(pins):
   nonlocal total
   vals=[]
   for p in pins:
    ck=encode(pin(p));total+=1;require(total<=MAX_TOTAL_REFS,'pin ref cap')
    if ck not in seen:require(len(table)<MAX_REFS,'pin table cap');seen[ck]=len(table);table.append(p)
    vals.append(seen[ck])
   return vals
  x['marker_pins']={'pin_refs':refs(x['marker_pins'])}
  for r in x.get('descriptor_proof',[]):r[2]={'pin_refs':refs(r[2])}
  out.append(x)
 raw=encode(dict(version=PINS,frames=out,pin_table=table,canonical_sha=[h(r) for r in frames],source_authority=False,execution_permitted=False));require(len(raw)<=MAX,'pin table bytes');return raw

def pin_table_unpack(raw):
 x=parse(raw,MAX);require(set(x)=={'version','frames','pin_table','canonical_sha','source_authority','execution_permitted'} and x['version']==PINS and x['source_authority']is False and x['execution_permitted']is False,'pin table schema');table=x['pin_table'];require(type(table)is list and len(table)<=MAX_REFS and len(set(encode(pin(p)) for p in table))==len(table),'duplicate pin');require(type(x['frames'])is list and 0<len(x['frames'])<=MAX_BATCH and type(x['canonical_sha'])is list and len(x['canonical_sha'])==len(x['frames']) and all(digest(v) for v in x['canonical_sha']),'batch frame cap');out=[];total=0;expanded=0
 def expand(o):
  nonlocal total
  require(type(o)is dict and set(o)=={'pin_refs'} and type(o['pin_refs'])is list,'pin refs');total+=len(o['pin_refs']);require(total<=MAX_TOTAL_REFS and all(type(i)is int and 0<=i<len(table) for i in o['pin_refs']),'pin ref bounds');return [table[i] for i in o['pin_refs']]
 for f in x['frames']:
  f['marker_pins']=expand(f['marker_pins'])
  for r in f.get('descriptor_proof',[]):r[2]=expand(r[2])
  data=encode(f);expanded+=len(data);require(expanded<=MAX_EXPANDED,'expanded byte cap');out.append(data)
 require([h(r) for r in out]==x['canonical_sha'] and pin_table_pack(out)==raw,'pin table reconstruction/noncanonical');return out
