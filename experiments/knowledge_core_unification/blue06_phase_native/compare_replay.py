"""Historical exposure reproducibility, not an independent seed."""
import argparse,json,hashlib,collections
from pathlib import Path
import gzip

def read(p):
 if p.is_dir():
  paths=sorted(p.glob('3089.part-*.jsonl.gz'))
 else:paths=[p]
 for q in paths:
  with (gzip.open(q,'rt') if q.suffix=='.gz' else q.open())as f:
   for l in f:
    try:yield json.loads(l)
    except json.JSONDecodeError:break

def comparable(r):
 # Do not compare timestamps/arm metadata or upgraded sidecar contract.
 if r['stage'] in ('start','same_owner_anchor','terminal'):return None
 if r.get('credit_arm','') not in ('','stock','slack_compensated'):return None
 if r['stage']=='live_W':return None
 if r['stage'] in ('arm_restored','arm_start','arm_terminal'):return None
 # Cross-process whole-state digest differs even when published physical
 # receipts agree; keep anchor comparison raw, and report these keys
 # separately rather than pretending whole-owner parity across processes.
 return {k:v for k,v in r.items() if k not in ('owner','owner_after')}

def key(r):
 return r.get('credit_arm','A'),r['stage']

def digest(r):
 return hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def one(path):
 g=collections.defaultdict(list); anchors={}
 for r in read(path):
  if r['stage'] in ('initial_anchor','A_qualified','same_owner_anchor'):
   anchors[r['stage']]={k:r[k]for k in ('sha256','owner','W','snapshot','bank','sidecar','epoch','clock','rows') if k in r}
  v=comparable(r)
  if v is not None:g[key(v)].append(digest(v))
 return g,anchors

def main():
 p=argparse.ArgumentParser();p.add_argument('old',type=Path);p.add_argument('new',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 old,oa=one(a.old);new,na=one(a.new)
 per={}
 for key in old.keys()&new.keys():
  x,y=old[key],new[key];n=min(len(x),len(y));per['/'.join(key)]=dict(old=len(x),new=len(y),overlap=n,exact=sum(i==j for i,j in zip(x,y)),first_mismatch=next((k for k,(i,j) in enumerate(zip(x,y))if i!=j),None))
 result=dict(anchors={k:dict(old=oa[k],new=na[k],exact=oa[k]==na[k])for k in oa.keys()&na.keys()},stages=per)
 a.out.write_text(json.dumps(result,indent=2,sort_keys=True))
if __name__=='__main__':main()
