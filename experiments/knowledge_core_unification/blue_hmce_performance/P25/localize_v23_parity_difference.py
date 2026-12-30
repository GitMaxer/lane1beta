#!/usr/bin/env python3
"""Posthoc exact raw diff of old vs V23, no state normalization or retry."""
import argparse,collections,hashlib,json
from pathlib import Path

def diff(a,b,p=''):
 if type(a)!=type(b):return [(p,'type',type(a).__name__,type(b).__name__)]
 if isinstance(a,dict):
  out=[]
  for k in sorted(set(a)|set(b)):
   if k not in a or k not in b:out.append((p+'/'+k,'missing',k in a,k in b))
   else:out.extend(diff(a[k],b[k],p+'/'+k))
  return out
 if isinstance(a,list):
  out=[(p,'length',len(a),len(b))]if len(a)!=len(b)else[]
  for i,(x,y)in enumerate(zip(a,b)):out.extend(diff(x,y,p+'/'+str(i)))
  return out
 if a!=b:return [(p,'value',a if not isinstance(a,str)or len(a)<512 else 'sha:'+hashlib.sha256(a.encode()).hexdigest(),b if not isinstance(b,str)or len(b)<512 else 'sha:'+hashlib.sha256(b.encode()).hexdigest())]
 return []

def run(raw):
 h=hashlib.sha256();groups=collections.defaultdict(lambda:dict(panels=[],nested=[],terminal=[],restored=[]));term=None;size=raw.stat().st_size;used=0;n=0
 with raw.open('rb') as f:
  while used<size:
   l=f.readline(size-used)
   if not l.endswith(b'\n'):break
   used+=len(l);h.update(l);n+=1;r=json.loads(l);st=r['stage']
   if st=='terminal':term=r;continue
   if st not in ('parity_panel','nested','arm_terminal','restored'):continue
   g=groups[r['mode'],r['implementation']];x={k:v for k,v in r.items()if k not in ('mode','implementation')};g[{'parity_panel':'panels','nested':'nested','arm_terminal':'terminal','restored':'restored'}[st]].append(x)
 out={}
 for m in {k[0]for k in groups}:
  if (m,'old')not in groups or (m,'kernel_v23')not in groups:continue
  a,b=groups[m,'old'],groups[m,'kernel_v23'];z={}
  for k in ('panels','nested','terminal','restored'):
   ds=[];counts=collections.Counter();pairs=0
   for i,(x,y)in enumerate(zip(a[k],b[k])):
    pairs+=1;rows=diff(x,y)
    if rows:ds.append(dict(index=i,source=x.get('source'),tag=x.get('tag'),stage=x.get('stage'),old_nested_stage=x.get('receipt',{}).get('stage'),leaves=rows));counts.update(d[0]for d in rows)
   z[k]=dict(old=len(a[k]),kernel=len(b[k]),aligned=pairs,exact=pairs-len(ds),different=len(ds),diff_paths=dict(counts),diffs=ds)
  out[m]=z
 return dict(raw_complete_prefix_sha=h.hexdigest(),complete_bytes=used,partial_bytes=size-used,records=n,terminal=term,modes=out,scope='strict observed raw receipt diff, no normalization; owner aggregate digests not field tree evidence')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args();d=run(a.raw);a.out.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n');print({m:{k:(z['aligned'],z['exact'],z['diff_paths'])for k,z in q.items()}for m,q in d['modes'].items()})
