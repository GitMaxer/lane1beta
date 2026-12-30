#!/usr/bin/env python3
"""Independent actual G12c route-memory eligibility (TRAIN only; held diagnostic)."""
import gzip,json,collections as C,hashlib,sys
from pathlib import Path
files=sorted(Path(sys.argv[1]).glob('*.jsonl.gz'));h=hashlib.sha256();n=0;cases={};panels={};lessons=C.defaultdict(list);writes={}
for f in files:
 for l in gzip.open(f,'rb'):
  h.update(l);n+=1;r=json.loads(l);st=r['stage'];a=r.get('arm')
  if st=='start':cases={x['key']:x for x in r['cases']}
  if a=='stock_A' and st=='hmce_train_physical':lessons[r['wave'],r['lesson'],r['key']].append(r)
  if a=='stock_A' and st=='ca3_write':writes[r['wave'],r['lesson'],r['key']]=r['selected']
  if st=='panel' and ((a=='stock_A'and r['tag']=='post-first')or(a in('stock','precleanup_only','conflict_true')and r['tag']=='retention-first')):
   ca=next(x for x in r['events']if x['stage']=='ca3_cleanup');p=[x for x in r['events']if x['stage']=='physical'];o=[x for x in p if x['position']==0 and not x['prep']];pre=[x for x in p if x['prep']];rd=next(x for x in r['events']if x['stage']=='decoder_component'and x['pos']==0);assert p and o and pre
   for x in p:assert len(x['active']) in(2,3)and len(set(x['active']))==len(x['active'])and all(type(i)is int and 0<=i<4 for i in x['active'])
   panels[a,r['key']]=dict(key=r['key'],exact=r['exact'],row=ca['top_index'],q=ca['pole']['sha256'],first=tuple(p[0]['active']),onset=tuple(o[0]['active']),pre=tuple(tuple(x['active'])for x in pre),pos0=tuple(tuple(x['active'])for x in o),traj=tuple(tuple(x['active'])for x in p),ticks=len(p),read=rd['read']['sha256'],score=r['ranks'][0]['score_f32_sha256'],spikes=tuple(x['spikes']['sha256']for x in p))
assert n==9819 and h.hexdigest()=='670d8c76a7a8d1452429b8dac782bb69e39bff0107de9ea2cd73687db697f4de' and len(lessons)==len(writes)==96
free=C.defaultdict(list);trained=C.defaultdict(list);family=C.defaultdict(list)
for (a,k),r in panels.items():
 if a=='stock_A' and cases[k]['split']=='train':free[cases[k]['route_key']].append(r)
for k,p in lessons.items():
 w,i,src=k;assert cases[src]['split']=='train' and len(p)==10;on=next(x for x in p if x['position']==0);route=tuple(on['active']);x=(w,src,writes[k],route,tuple(sorted(route)));trained[src].append(x);family[cases[src]['route_key']].append(x)
def same(rs,f):return len({r[f]for r in rs})==1
assert len(free)==8 and all(len(v)==2 for v in free.values())and len(trained)==16 and all(len(v)==6 for v in trained.values())
report=dict(raw_sha=h.hexdigest(),lines=n,free_train_by_key={k:[dict(x)for x in v]for k,v in free.items()},free_agree={f:sum(same(v,f)for v in free.values())for f in ('row','q','first','onset','pre','pos0','traj')},train_repeat_agree={name:{str(i):sum(same(v,i)for v in g.values())for i in(2,3,4)}for name,g in [('exact_raw',trained),('key',family)]},late_repeat_agree={name:{str(i):sum(same([x for x in v if x[0]==3],i)for v in g.values())for i in(2,3,4)}for name,g in [('exact_raw',trained),('key',family)]},train_onset_rows={k:v for k,v in trained.items()},prior_global_trajectory_unique=len({r['traj']for(a,k),r in panels.items()if a=='stock_A'}),train_physiology_available=sum(x['physiology']is not None for v in lessons.values()for x in v),cross={})
for a in('stock','precleanup_only','conflict_true'):
 ks=[k for aa,k in panels if aa==a];report['cross'][a]={sub:dict(n=len(q),same={f:sum(panels['stock_A',k][f]==panels[a,k][f]for k in q)for f in('row','q','first','onset','pre','pos0','traj','ticks','read','score','spikes')})for sub,q in [('all',ks),('train',[k for k in ks if cases[k]['split']=='train']),('prior',[k for k in ks if panels['stock_A',k]['exact'] is True])]}
report['candidate']='ABSTAIN: no TRAIN raw pair same live row/pole; global shared route, no deranged source-route sham; no ATP telemetry';print(json.dumps(report,indent=2,sort_keys=True))
