#!/usr/bin/env python3
"""Independent per-query truth/distractor/margin and gate validation."""
import argparse,gzip,json,hashlib
from pathlib import Path
import numpy as np

def audit(raw,source):
 r=json.loads(raw);v=json.loads(source);assert r['v29_raw_sha']==hashlib.sha256(source).hexdigest();g={}
 for x in v['source_records']:g.setdefault(x['seed'],[]).append(x)
 count=0;panels=0
 for name,data in r['results'].items():
  branches={'4073':data}if name=='transported_4073'else data
  for seed,arms in branches.items():
   t=[x for x in g[int(seed)]if x['key'].startswith('train-')];h={x['key']:x for x in g[int(seed)]if not x['key'].startswith('train-')};assert len(t)==8 and len(h)==24
   for arm,d in arms.items():
    if 'rows'not in d:assert d['available']is False;continue
    rows=d['rows'];assert len(rows)==len(h)==d['n']and {z['key']for z in rows}==set(h);panels+=1;count+=len(rows)
    for z in rows:
     x=h[z['key']];assert (z['ref'],z['role'],z['raw_sha'])==(x['ref'],x['role'],x['raw_sha']);scores=z['nearest_scores'];assert len(scores)==8
     p=[q for y,q in zip(t,scores)if y['ref']==x['ref']and y['role']!=x['role']];same=[q for y,q in zip(t,scores)if y['ref']!=x['ref']and y['role']==x['role']];opp=[q for y,q in zip(t,scores)if y['ref']!=x['ref']and y['role']!=x['role']];assert len(p)==1 and len(same)==len(opp)==3;cs=z['centroid_scores'];assert set(cs)=={a['ref']for a in t}
     vals=dict(opposite_positive=p[0],same_role_foreign_margin=p[0]-max(same),opposite_role_foreign_margin=p[0]-max(opp),all_foreign_margin=p[0]-max(same+opp),centroid_identity_margin=cs[x['ref']]-max(a for b,a in cs.items()if b!=x['ref']))
     assert all(abs(z[k]-a)<1e-12 for k,a in vals.items())
    for k,m in d['metrics'].items():assert m['positive']==sum(z[k]>1e-10 for z in rows)and abs(m['median']-np.median([z[k]for z in rows]))<1e-12
 for key,v in r['primary'].items():
  mode,loc=key.rsplit('_',1);flags=[]
  for seed in ('4057','4073'):
   m=r['results'][mode][seed];a=m[loc+'_r1']['metrics'];b=m[loc+'_deranged_r1']['metrics'];c=m['raw']['metrics'];flags.append(a['all_foreign_margin']['positive']>max(b['all_foreign_margin']['positive'],c['all_foreign_margin']['positive'])and a['centroid_identity_margin']['positive']>=c['centroid_identity_margin']['positive'])
  assert (v['cal_gate'],v['held_gate'],v['relative_gain_both'])==(flags[0],flags[1],all(flags))and v['native_qualified']is False
 assert not r['release_permitted']and r['native_updates']==0
 return dict(audit='PASS',raw_sha=hashlib.sha256(raw).hexdigest(),source_sha=hashlib.sha256(source).hexdigest(),retrieval_panels=panels,held_cases=count,scope='independent detached identity margin arithmetic, no native read or target')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('source',type=Path);a=p.parse_args();print(json.dumps(audit(gzip.decompress(a.raw.read_bytes()),gzip.decompress(a.source.read_bytes())),sort_keys=True,indent=2))
