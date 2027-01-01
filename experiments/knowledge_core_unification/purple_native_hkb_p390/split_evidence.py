"""Lossless transparent JSON evidence shards; no base64/gzip or private paths.

Restore the exact original canonical JSON bytes from semantic list/dict row
groups, each <= 500,000 bytes. Per-file SHA256, structure/path and original
byte SHA verified. Source raw evidence can be omitted from publication.
"""
import argparse,json,hashlib,re
from pathlib import Path
LIMIT=500000
TARGET=440000
MARK='__purple_chunked_node__'
def encode(x):return (json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def sha(b):return hashlib.sha256(b).hexdigest()
def safe_file(root,name):
 if not isinstance(name,str)or Path(name).name!=name or name in ('','.','..'):raise ValueError('unsafe shard filename')
 return root/name
def write(root,name,doc):
 b=encode(doc)
 if len(b)>LIMIT:raise ValueError('oversize transparent shard')
 p=safe_file(root,name);p.write_bytes(b);return dict(file=name,bytes=len(b),sha256=sha(b))
def read(root,r):
 p=safe_file(root,r['file']);b=p.read_bytes()
 if len(b)!=r['bytes']or len(b)>LIMIT or sha(b)!=r['sha256']:raise ValueError('evidence shard hash/size mismatch: '+p.name)
 return json.loads(b)
def split_one(source,root):
 raw=source.read_bytes()
 if len(raw)<=LIMIT:return None
 doc=json.loads(raw)
 if encode(doc)!=raw:raise ValueError('noncanonical raw receipt; refusing lossy serialization')
 if b'/workspace/'in raw or b'/home/agent/'in raw:raise ValueError('private path in evidence; refusal')
 root.mkdir(parents=True,exist_ok=True)
 manifest_path=root/'manifest.json'
 if manifest_path.exists():
  check=restore(manifest_path)
  if check!=raw:raise ValueError('existing immutable shards differ')
  return json.loads(manifest_path.read_text())
 nodes={};serial=0
 def process(x,path):
  nonlocal serial
  if isinstance(x,dict)and MARK in x:raise ValueError('reserved evidence shard marker collision')
  if len(encode(x))<=TARGET:return x
  if isinstance(x,list):
   items=[process(v,path+[i])for i,v in enumerate(x)]
   if len(encode(items))<=TARGET:return items
   kind='list';sequence=list(enumerate(items))
  elif isinstance(x,dict):
   items={k:process(x[k],path+[k])for k in sorted(x)}
   if len(encode(items))<=TARGET:return items
   kind='dict';sequence=list(items.items())
  else:raise ValueError('oversize leaf cannot be transparently row-sharded')
  serial+=1;ident=f'n{serial:04d}';slug='.'.join(str(i)for i in path)or 'root'
  slug=re.sub(r'[^A-Za-z0-9._-]','_',slug)[:100];parts=[];pending=[];start=0
  def payload(rows,offset):
   return dict(node=ident,path=path,kind=kind,start=offset,end=offset+len(rows),items=[v for k,v in rows]if kind=='list'else {k:v for k,v in rows})
  def flush():
   nonlocal pending,start
   if not pending:return
   d=payload(pending,start)
   r=write(root,f'{slug}-{ident}-{start:05d}.json',d);r.update(start=start,end=start+len(pending));parts.append(r);start+=len(pending);pending=[]
  for kv in sequence:
   if pending and len(encode(payload(pending+[kv],start)))>TARGET:flush()
   pending.append(kv)
   if len(encode(payload(pending,start)))>LIMIT:raise ValueError('single semantic row too large after recursive sharding')
  flush();nodes[ident]=dict(path=path,kind=kind,length=len(sequence),parts=parts)
  assert start==len(sequence)
  return {MARK:ident}
 template=process(doc,[]);tr=write(root,'template.json',template)
 manifest=dict(schema='purple-transparent-evidence-shard-v1',source_name=source.name,raw_sha256=sha(raw),raw_bytes=len(raw),canonical='UTF8 json sort_keys=true indent=2 allow_nan=false plus newline',per_file_limit=LIMIT,template=tr,nodes=nodes)
 write(root,'manifest.json',manifest)
 assert restore(manifest_path)==raw
 return manifest

def restore(manifest_path):
 root=manifest_path.parent;mb=manifest_path.read_bytes()
 if len(mb)>LIMIT:raise ValueError('oversize manifest')
 m=json.loads(mb)
 if m['schema']!='purple-transparent-evidence-shard-v1'or m['per_file_limit']!=LIMIT:raise ValueError('unknown evidence manifest schema')
 seen=set();files={m['template']['file'],'manifest.json'};template=read(root,m['template'])
 def expand(x,path):
  if isinstance(x,dict)and MARK in x:
   if set(x)!={MARK}:raise ValueError('invalid placeholder shape')
   ident=x[MARK]
   if ident in seen:raise ValueError('duplicate evidence placeholder')
   seen.add(ident);node=m['nodes'][ident];assert node['path']==path and node['kind']in ('list','dict')
   kind=node['kind'];out=[]if kind=='list'else {};offset=0
   for ref in node['parts']:
    assert ref['file']not in files;files.add(ref['file']);d=read(root,ref)
    assert d['node']==ident and d['path']==path and d['kind']==kind and d['start']==ref['start']==offset and d['end']==ref['end']
    items=d['items'];assert len(items)==d['end']-offset
    if kind=='list':
     assert isinstance(items,list);out.extend(expand(v,path+[offset+i])for i,v in enumerate(items))
    else:
     assert isinstance(items,dict)and not out.keys()&items.keys();out.update({k:expand(v,path+[k])for k,v in items.items()})
    offset=d['end']
   assert offset==node['length']and len(out)==node['length'];return out
  if isinstance(x,list):return [expand(v,path+[i])for i,v in enumerate(x)]
  if isinstance(x,dict):return {k:expand(v,path+[k])for k,v in x.items()}
  return x
 result=expand(template,[])
 if seen!=m['nodes'].keys():raise ValueError('unused/missing evidence shard nodes')
 if files!={p.name for p in root.iterdir()if p.is_file()}:raise ValueError('unexpected or missing shard file')
 raw=encode(result)
 if len(raw)!=m['raw_bytes']or sha(raw)!=m['raw_sha256']:raise ValueError('original raw evidence digest mismatch')
 return raw
def available(evidence,name):
 return (evidence/name).is_file()or (evidence/'split'/Path(name).stem/'manifest.json').is_file()
def load(evidence,name):
 p=evidence/name
 if p.is_file():return json.loads(p.read_bytes())
 return json.loads(restore(evidence/'split'/Path(name).stem/'manifest.json'))
def main():
 p=argparse.ArgumentParser();sub=p.add_subparsers(dest='operation',required=True)
 q=sub.add_parser('split');q.add_argument('evidence',type=Path)
 q=sub.add_parser('verify');q.add_argument('evidence',type=Path)
 q=sub.add_parser('restore');q.add_argument('manifest',type=Path);q.add_argument('--out',type=Path,required=True)
 a=p.parse_args()
 if a.operation=='restore':
  if a.out.exists():raise FileExistsError(a.out)
  a.out.write_bytes(restore(a.manifest));return
 if a.operation=='split':
  for source in sorted(a.evidence.glob('*.json')):
   if source.stat().st_size>LIMIT:split_one(source,a.evidence/'split'/source.stem)
 manifests=sorted((a.evidence/'split').glob('*/manifest.json'));records=[]
 for m in manifests:
  raw=restore(m);d=json.loads(m.read_bytes());p=a.evidence/d['source_name']
  if p.is_file():assert p.read_bytes()==raw
  records.append(dict(name=d['source_name'],raw_bytes=len(raw),raw_sha256=sha(raw),parts=sum(len(n['parts'])for n in d['nodes'].values()),max_shard_bytes=max(q.stat().st_size for q in m.parent.iterdir()if q.is_file())))
 print(json.dumps(dict(receipts=records,verified=len(records),raw_bytes=sum(r['raw_bytes']for r in records)),sort_keys=True,indent=2))
if __name__=='__main__':main()
