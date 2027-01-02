import json,sys,collections,math
from pathlib import Path
import numpy as np
def cos(a,b):
 a=np.array(a).flatten();b=np.array(b).flatten()
 return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b))) if np.linalg.norm(a)*np.linalg.norm(b)>1e-12 else None
def dist(a,b):
 a=np.array(a).flatten();b=np.array(b).flatten();return float(np.linalg.norm(a-b))
def summary(path):
 d=json.loads(Path(path).read_text());rows=d['rows'];index={(r['seed'],r['source'],r['state'],r['arm']):r for r in rows}
 assert len(index)==len(rows)
 seeds=sorted({r['seed'] for r in rows});arms=sorted({r['arm'] for r in rows})
 def at(seed,src,state,arm):return index[seed,src,state,arm]
 s=dict(physical_ticks=d['physical_ticks'],rows=len(rows),seeds=seeds,owners={str(k):at(k,0,'mid','native')['owners'] for k in seeds},poles_by_source={str(k):[at(k,i,'mid','native')['select']['indices'] for i in range(len(d['sources']))] for k in seeds})
 pairs={}
 for arm in arms:
  for lo,hi in [('low','high'),('low','mid'),('mid','high'),('da_low','da_high'),('off_low','off_high')]:
   ab=[(at(k,i,lo,arm),at(k,i,hi,arm)) for k in seeds for i in range(len(d['sources'])) if (k,i,lo,arm) in index and (k,i,hi,arm) in index]
   if not ab:continue
   p={}
   for name,f in [('raw',lambda r:r['raw_sha']),('selection',lambda r:r['select']),('query',lambda r:r['sequence']['sha']),('source',lambda r:r['source_sha']),('bank',lambda r:r['bank'])]:
    p[name+'_exact']=sum(f(a)==f(b) for a,b in ab)
   delta=[dist(a['sequence']['q'],b['sequence']['q']) for a,b in ab]
   p['query_distance_mean']=float(np.mean(delta));p['query_distance_max']=max(delta)
   p['count']=len(ab)
   p['physical_exact']={key:sum(a['physical'][t]['sha'][key]==b['physical'][t]['sha'][key] for a,b in ab for t in (0,1)) for key in ab[0][0]['physical'][0]['sha']}
   p['native_anchor_nearest_count']=[sum(max(range(len(r['rank'])),key=r['rank'].__getitem__)==r['select']['indices'][0] for r in [x[j] for x in ab]) for j in (0,1)]
   p['true_imprinted_owner_nearest_count']=[sum(max(range(len(r['rank'])),key=r['rank'].__getitem__)==r['owners'][r['source']] for r in [x[j] for x in ab]) for j in (0,1)]
   p['native_anchor_min_cos']=[min(r['rank'][r['select']['indices'][0]] for r in [x[j] for x in ab] if r['select']['indices'][0]>=0) for j in (0,1)]
   pairs[arm+':'+lo+'-'+hi]=p
 s['pairs']=pairs
 contrast={}
 for arm in arms:
  for state in ('low','mid','high'):
   ab=[(at(k,i,state,arm),at(k,i+1,state,arm)) for k in seeds for i in range(0,len(d['sources']),2)]
   c=dict(count=len(ab),same_selected=sum(a['select']['indices']==b['select']['indices'] for a,b in ab),same_q=sum(a['sequence']['sha']==b['sequence']['sha'] for a,b in ab),q_dist=[dist(a['sequence']['q'],b['sequence']['q']) for a,b in ab],physical_exact={key:sum(a['physical'][t]['sha'][key]==b['physical'][t]['sha'][key] for a,b in ab for t in (0,1)) for key in ab[0][0]['physical'][0]['sha']})
   c['q_distance_mean']=float(np.mean(c['q_dist']))
   contrast[arm+':'+state]=c
 s['contrast']=contrast
 # Cross-state held-source nearest centroid, no owner lookup, purely diagnostic.
 ranks={}
 for arm in arms:
  for field in ('q','ec','dg','ca3','context'):
   successes=0;total=0;ties=0;margins=[]
   def vec(r):return r['sequence']['q'] if field=='q' else r['physical'][0][field]
   for k in seeds:
    templates=[vec(at(k,i,'mid',arm)) for i in range(len(d['sources']))]
    for i in range(len(d['sources'])):
     for state in ('low','high'):
      r=at(k,i,state,arm);sim=[cos(vec(r),x) for x in templates]
      if any(x is None for x in sim):continue
      margin=sim[i]-max(sim[:i]+sim[i+1:]);margins.append(margin);successes+=margin>1e-8;ties+=abs(margin)<=1e-8;total+=1
   ranks[arm+':'+field]=dict(good=int(successes),ties=int(ties),total=total,min_margin=min(margins) if margins else None)
 s['cross_state_unique_rank']=ranks
 return s
if __name__=='__main__':
 result=summary(sys.argv[1]);Path(sys.argv[2]).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(result,indent=2))
