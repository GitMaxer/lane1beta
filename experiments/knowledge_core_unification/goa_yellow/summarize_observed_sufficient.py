import argparse,json,statistics
from collections import defaultdict,Counter
from pathlib import Path
M=statistics.median

def main():
 p=argparse.ArgumentParser();p.add_argument('--raw',required=True,type=Path);p.add_argument('--cpu',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args();R=json.loads(a.raw.read_text());C=json.loads(a.cpu.read_text());by=defaultdict(dict)
 for r in R:
  assert r['work']<=r['cap']
  if r['mode']!='cold_complete':assert r['work']==sum(r[k] for k in ('preflight','probe','verification','output','conditional'));assert r['obs']=='missing' or not r['conditional_attempted']
  by[r['case_index'],r['cap']][r['mode']]=r
 modes=('slot','view','legacy','catalog','cold_complete');summ={};pairs={};static={}
 for cap in (128,512,10000):
  for panel in ('all','author','generated'):
   for mode in modes:
    rows=[v[mode] for (j,k),v in by.items() if k==cap and (panel=='all' or v[mode]['panel']==panel)];summ[f'{cap}:{panel}:{mode}']=dict(n=len(rows),qualified=sum(r['qualified'] for r in rows),work=sum(r['work'] for r in rows),pin_work=sum(r['pin_work'] for r in rows),status=dict(Counter(r['status'] for r in rows)))
  for m in ('view','legacy','catalog'):
   for subset,fn in [('all',lambda r:True),('direct',lambda r:r['obs'] in ('observed','conflict')),('missing',lambda r:r['obs']=='missing')]:
    z=[(v['slot'],v[m]) for (j,k),v in by.items() if k==cap and fn(v['slot'])];pp=[(x,y) for x,y in z if x['qualified'] and y['qualified']];assert all((x['status'],x['values'])==(y['status'],y['values']) for x,y in pp)
    pairs[f'{cap}:{m}:{subset}']=dict(n=len(z),both_qualified=len(pp),slot_only=sum(x['qualified'] and not y['qualified'] for x,y in z),control_only=sum(y['qualified'] and not x['qualified'] for x,y in z),slot_work=sum(x['work'] for x,y in pp),control_work=sum(y['work'] for x,y in pp),pin_work=sum(x['pin_work'] for x,y in pp),slot_less=sum(x['work']<y['work'] for x,y in pp))
  # Equivalent full conditional goal only after caller verified missing branch;
  # direct observation success vs stronger full static not a speed pair.
  z=[(v['slot'],v['cold_complete']) for (j,k),v in by.items() if k==cap and v['slot']['obs']=='missing'];pp=[(x,y) for x,y in z if x['conditional_qualified'] and y['qualified']];assert all(x['values']==y['values'] for x,y in pp)
  static[str(cap)]=dict(missing_n=len(z),both_qualified=len(pp),ladder_only=sum(x['conditional_qualified'] and not y['qualified'] for x,y in z),static_only=sum(y['qualified'] and not x['conditional_qualified'] for x,y in z),slot_work=sum(x['work'] for x,y in pp),static_work=sum(y['work'] for x,y in pp),pin_work=sum(x['pin_work'] for x,y in pp))
 cgroup=defaultdict(list)
 for r in C:cgroup[r['case'],r['mode']].append(r)
 cpu=[]
 for (case,mode),g in sorted(cgroup.items()):
  assert len(g)==2 and len({r['work'] for r in g})==1 and len({r['status'] for r in g})==1;assert all(r['values']==g[0]['values'] for r in g)
  warm=[x['cpu_ns'] for r in g for x in r['warm_batches']];reps=[M([x['cpu_ns'] for x in r['warm_batches']]) for r in g]
  cpu.append(dict(case=case,mode=mode,work=g[0]['work'],pin_work=g[0]['pin_work'],status=g[0]['status'],values=g[0]['values'],cold_cpu_ns=M([r['first']['cpu_ns'] for r in g]),warm_cpu_ns=M(warm),import_cpu_ns=M([r['import_time']['cpu_ns'] for r in g]),setup_cpu_ns=M([r['setup_time']['cpu_ns'] for r in g]),pin_cpu_ns=M([r['pin_time']['cpu_ns'] for r in g]),rep_ratio=max(reps)/min(reps),conditional_modules_loaded=g[0]['conditional_modules_loaded']))
 a.output.write_text(json.dumps(dict(summary=summ,pairs=pairs,static_missing=static,cpu=cpu),ensure_ascii=False,separators=(',',':')))
if __name__=='__main__':main()
