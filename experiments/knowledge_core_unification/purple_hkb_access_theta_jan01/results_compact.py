"""Transparent audit-table deduplication (not an authority/transport codec)."""
from pathlib import Path
from hashlib import sha256
import json,sys
from experiments.knowledge_core_unification.hkb.contract import encode,require
STATIC=('seed','width','index','kind','truth_route','theta_route','route_score','marker_key','marker_pins','marker_rows','content_rows','theta_sha')
RECEIPTS=('theta_receipt','fixed_receipt','oracle_receipt')
def compact(raw):
 data=json.loads(raw);out=[]
 for w in data:
  rows=w['rows'];statics={};receipts=[];index={};dynamic=[]
  for r in rows:
   i=r['index'];st={k:r[k] for k in STATIC};require(i not in statics or encode(statics[i])==encode(st),'fixed input across phases');statics[i]=st;z={k:v for k,v in r.items() if k not in STATIC};z['input_ref']=i
   for k in RECEIPTS:
    if z[k] is None:continue
    v=z[k];token=encode(v)
    if token not in index:index[token]=len(receipts);receipts.append(v)
    z[k]=index[token]
   dynamic.append(z)
  require(sorted(statics)==list(range(len(statics))),'contiguous input refs');out.append({k:v for k,v in w.items() if k!='rows'}|dict(inputs=[statics[i] for i in sorted(statics)],receipts=receipts,dynamic=dynamic))
 return encode(dict(version='theta.held-audit-table.v1',raw_sha=sha256(raw).hexdigest(),worlds=out))
def expand(raw):
 x=json.loads(raw);out=[]
 for w in x['worlds']:
  rows=[]
  for r in w['dynamic']:
   z=dict(r);i=z.pop('input_ref');require(type(i)is int and 0<=i<len(w['inputs']),'input ref')
   for k in RECEIPTS:
    v=z[k]
    if v is not None:require(type(v)is int and 0<=v<len(w['receipts']),'receipt ref');z[k]=w['receipts'][v]
   rows.append(w['inputs'][i]|z)
  out.append({k:v for k,v in w.items() if k not in ('inputs','receipts','dynamic')}|dict(rows=rows))
 result=encode(out);require(sha256(result).hexdigest()==x['raw_sha'],'raw digest exact reconstruction');return result
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='expand':Path('held.json').write_bytes(expand(Path('held_compact.json').read_bytes()))
 else:
  old=Path('held.json').read_bytes();new=compact(old);assert expand(new)==old;Path('held_compact.json').write_bytes(new);print(json.dumps(dict(old_bytes=len(old),compact_bytes=len(new),raw_sha=sha256(old).hexdigest(),exact=True)))
