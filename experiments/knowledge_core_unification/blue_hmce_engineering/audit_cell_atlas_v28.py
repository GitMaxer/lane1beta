#!/usr/bin/env python3
"""Independent raw-source and per-cell evidence audit (not a native audit)."""
import argparse,base64,gzip,json,hashlib
from collections import defaultdict
from itertools import product
from pathlib import Path
from crossed_v7 import Source,pair_group
from property_bridge_v7 import measurements
from bridge_lifecycle_v21 import CONTEXTS
from run_bridge_lifecycle_v21 import registry
from typed_geometry import require,canon,sha

def audit(raw):
 r=json.loads(raw);reg=registry();assert r['registry']==reg.digest and r['native_updates']==0 and not r['release_permitted'];q=base64.b64decode(r['native_q_b64']);assert len(q)==256 and sha(q)==r['native_q_sha'];counts={}
 for scenario,s in r['scenarios'].items():
  allsha=set();families={};by=defaultdict(list);mby={}
  for x in s['source_receipts']:
   b=base64.b64decode(x['raw_b64']);h=sha(b);assert h==x['raw_sha'] and h not in allsha and x['source_id']=='v25-'+h[:32];allsha.add(h);p=pair_group(b);assert reg.allows(x['window'],x['split'],p)
   for ref in p:
    key=(x['window'],x['split'],p);assert families.setdefault(ref,key)==key
   src=Source(x['source_id'],x['revision'],b,x['split'],x['category'],x['window'],x['task']);ms=measurements(src);assert len(ms)==2
   for m in ms:by[x['window'],x['split']].append(m);mby[m.digest]=m
  active={};first={};panels=0;rows=0;statechanges=0;wrong=0
  for w,x in enumerate(s['windows']):
   assert x['window']==w and x['diagnostic']['native_vector_sha']==sha(q) and x['diagnostic']['native_updates']==0 and x['admission']['native_updates']==0
   schema=x['admission']['schema']['details'];slots={f:set(v['slots'])for f,v in schema.items()}
   for z in x['admission']['changes']:
    f,d,c,k=z['key'];key=tuple(z['key']);old=z['before'];new=z['after'];assert active.get(key,dict(value=None,state='UNQUALIFIED',pending=None,window=-1,failures=0,evidence=[]))==old;statechanges+=1
    def evidence(wi):
     g={s:defaultdict(set)for s in ('fit','cal')}
     for sp in g:
      for m in by[wi,sp]:
       if m.situation!=c or m.mass!=int(m.mass):continue
       l=dict(m.labels)[f];p,v=(int(m.mass),l)if d=='A_to_B'else(l,int(m.mass))
       if p==k:g[sp][v].add(m.group)
     a,b=g['fit'],g['cal'];v=next(iter(a))if len(a)==1 else None;ok=v is not None and set(b)=={v}and len(a[v])==len(b[v])==2
     e=[[sp,[[str(v),[list(p)for p in sorted(ps)]]for v,ps in sorted(g[sp].items(),key=lambda z:str(z[0]))]]for sp in ('fit','cal')]
     return v if ok else None,set(a)|set(b),e
    v,observed,e=evidence(w);pv=evidence(w-1)[0]if w else None
    if d=='A_to_B'and v not in slots[f]:v=None
    assert z['current_qualified']==v and z['previous_qualified']==pv and new['evidence']==e
    assert z['explicit_conflict']==(old['value']is not None and any(y!=old['value']for y in observed))
    if new['state']=='ACTIVE':
     assert v is not None and new['value']==v and (pv==v or old['state']=='ACTIVE' and old['value']==v);first.setdefault(key,v)
    active[key]=new
   cap=x['admission']['capacity'];assert cap['active_cells']==sum(z['state']=='ACTIVE'for z in active.values())and cap['active_cells']<=cap['dense_reserved_coefficients']
   for name,metrics in x['diagnostic']['metrics'].items():
    f,d=name.split(':');panels+=len(metrics)
    for policy,v in metrics.items():
     pr=v['rows'];assert len(pr)==v['n'] and len({y['source']for y in pr})==len(pr);rows+=len(pr)
     for y in pr:
      m=mby[y['source']];assert m.split=='heldout' and m.window==w and list(m.group)==y['group'] and m.situation==y['context'];actual=dict(m.labels)[f]if d=='A_to_B'else m.mass;k=m.mass if d=='A_to_B'else dict(m.labels)[f];assert actual==y['actual']and k==y['observed_input']
      if policy in ('adaptive','fixed'):
       cell=(f,d,m.situation,int(k)if d=='A_to_B'else k);st=active.get(cell,{});pred=first.get(cell)if policy=='fixed'else st.get('value')if st.get('state')=='ACTIVE'else None;assert pred==y['prediction']
      correct=(y['prediction']==actual if d=='A_to_B'else y['prediction']is not None and abs(y['prediction']-actual)<=1);assert correct==y['correct']
     assert v['covered']==sum(y['prediction']is not None for y in pr)and v['correct']==sum(y['correct']for y in pr)and v['wrong']==sum(y['prediction']is not None and not y['correct']for y in pr)
     if policy=='adaptive':wrong+=v['wrong']
  assert [(k,v)for k,v in sorted(active.items(),key=lambda x:repr(x[0]))]==[(tuple(k),v)for k,v in s['final_snapshot']['cells']]
  counts[scenario]=dict(sources=len(allsha),independent_refs=len(families),state_changes=statechanges,held_panels=panels,held_decisions=rows,adaptive_wrong=wrong,final_state=s['final_snapshot']['sha256'])
 return dict(raw_sha=sha(raw),audit='PASS',scenarios=counts,scope='detached controlled raw source only; no native owner or causal acquisition claim')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('file',type=Path);a=p.parse_args();print(json.dumps(audit(gzip.decompress(a.file.read_bytes())),sort_keys=True,indent=2))
