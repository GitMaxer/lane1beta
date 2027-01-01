import json,time,statistics,tracemalloc
from pathlib import Path
from collections import Counter
from experiments.knowledge_core_unification.hkb.contract import encode,require
from corroborate import *
from provider25 import *
from deep import Index
from provisional import choose_provisional

def mode(arm):return 'single' if arm=='single_greedy' else 'channel_count' if arm=='naive_two_routes' else 'strict'

def calibrate():
 counts=Counter();den=Counter();rows=[]
 for seed in DEV:
  w=build(seed,('cal',),cal=True)
  for c in w['cases'][:3]:
   scope,ident=location(w,c,'cal')
   for k in ACTIONS:
    event=observe(w,c,'cal',k);x=read_channel(w['body'],w['registry'],scope,ident,*k);counts[k]+=int(x['status']=='qualified');den[k]+=1;rows.append(dict(seed=seed,case=c['i'],source=x,mutation=event))
  print('calibration',seed,flush=True)
 a={k:(counts[k]+1)/(den[k]+2) for k in ACTIONS}
 data=dict(availability=[(k,v) for k,v in a.items()],counts=[(k,counts[k],den[k]) for k in ACTIONS],rows=rows)
 raw=encode(data);require(len(raw)<500000,'calibration evidence cap');Path('calibration.json').write_bytes(raw)
 return a

def trial(w,case,arm,avail):
 s=w['snapshot'];scope,ident=location(w,case,arm);q=case['q'];policy=mode(arm);reg=w['registry'];domains=reg.current(w['body']);t=time.perf_counter_ns();g,r,paths=enumerate_complete(s,q);initial_graph_ns=time.perf_counter_ns()-t
 pre=paths;asked=[];obs=[];support,status,claims=constrain(pre,obs,policy);steps=[];selection_ops=selection_ns=0
 if arm=='strict_static' and support:
  t=time.perf_counter_ns();fixed,n=static_plan(paths,avail,domains);selection_ns+=time.perf_counter_ns()-t;selection_ops+=n
 else:fixed=()
 while status=='ambiguous_paths' and len(asked)<CAP:
  t=time.perf_counter_ns()
  if arm=='strict_static':a=fixed[len(asked)];ops=0
  elif arm=='strict_provisional':a,ops=choose_provisional(support,obs,asked,avail,domains,CAP-len(asked))
  else:a,ops=choose(support,obs,asked,avail,domains,policy,CAP-len(asked))
  sn=time.perf_counter_ns()-t;selection_ns+=sn;selection_ops+=ops
  if a is None:break
  before=len(support);asked.append(a);t=time.perf_counter_ns();event=observe(w,case,arm,a);write_ns=time.perf_counter_ns()-t;t=time.perf_counter_ns();x=read_channel(w['body'],reg,scope,ident,*a);obs.append(x);support,status,claims=constrain(pre,obs,policy);read_ns=time.perf_counter_ns()-t
  independent,st=direct_filter(pre,obs,policy);require(independent==support and st==status,'independent flat exact candidate support differs')
  steps.append(dict(action=a,before_count=before,after_count=len(support),status=status,source_observation=x,mutation=event,selector_ops=ops,selector_ns=sn,write_ns=write_ns,source_read_filter_ns=read_ns))
 t=time.perf_counter_ns();f=frame(s,q,reg,scope,ident,asked,policy);raw=encode(f);frame_ns=time.perf_counter_ns()-t
 require(f['status']==status and f['support']==tuple(p.wire() for p in support),'actual current frame mismatch')
 t=time.perf_counter_ns();i=Index(w['body'],w['tag']);gg,rr,flat=enumerate_complete(i,q);oo=tuple(read_channel(w['body'],reg,scope,ident,*a) for a in asked);ind,st=direct_filter(flat,oo,policy);direct_ns=time.perf_counter_ns()-t
 require(st==status and ind==support and pre==flat,'independent direct live flat source mismatch')
 proof_ns=None
 if case['i']==0:
  t=time.perf_counter_ns();require(verify(w['body'],w['tag'],q,reg,scope,ident,asked,policy,raw),'independent current receiver mismatch');proof_ns=time.perf_counter_ns()-t
  if arm=='strict_adaptive':Path(f'example-{w["seed"]}.json').write_bytes(raw)
 truth=case['truth'];correct=status=='candidate_only' and len(truth)==1 and support==truth;false=status=='candidate_only' and not correct
 return dict(case=case['i'],kind=case['kind'],arm=arm,truth=tuple(p.wire() for p in truth),adversary=tuple(p.wire() for p in case['adversary']),asked=asked,status=status,pre_count=len(pre),remaining=len(support),correct=correct,false=false,steps=steps,claims=claims,initial_graph_ns=initial_graph_ns,selection_ns=selection_ns,selection_ops=selection_ops,frame_ns=frame_ns,direct_ns=direct_ns,proof_ns=proof_ns,wire_bytes=len(raw),wire_sha=sha256(raw).hexdigest(),source_state=s.state,final_support=tuple(p.wire() for p in support))
def run():
 a=calibrate()
 for seed in HELD:
  w=build(seed);records=[]
  for c in w['cases']:
   for arm in ARMS:
    row=trial(w,c,arm,a);records.append(row);print(seed,c['kind'],c['i'],arm,row['pre_count'],row['asked'],row['status'],row['correct'],row['false'],flush=True)
  for part in (0,1):
   rs=[r for r in records if (r['case']<5)==(part==0)];raw=encode(dict(seed=seed,part=part,availability=[(k,v) for k,v in a.items()],records=rs,initial_paths=tuple(p.wire() for p in w['paths']),memory=w['snapshot'].memory()));require(len(raw)<500000,'per-part evidence cap');Path(f'world-{seed}-{part}.json').write_bytes(raw)
  print('world complete',seed,flush=True)
if __name__=='__main__':run()
