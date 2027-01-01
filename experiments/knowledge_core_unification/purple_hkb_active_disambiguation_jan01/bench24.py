import json,time,statistics,tracemalloc
from pathlib import Path
from collections import Counter
from experiments.knowledge_core_unification.hkb.contract import encode,require
from active import *
from fixtures import *
from deep import Index

def ms(ns):return ns/1e6
def calibrate():
 counts=Counter();den=Counter();rows=[]
 for seed in DEV:
  w=build(seed,('cal',))
  for case in w['cases'][:7]:
   if case['kind']=='mixed':continue
   scope,ident=location(w,case,'cal')
   for k in QUESTIONS:
    event=observe(w,case,'cal',k);x=read_obs(w['body'],scope,ident,k);counts[k]+=int(x['status']=='qualified');den[k]+=1;rows.append(dict(seed=seed,case=case['i'],observation=x,mutation=event))
  print('calibration',seed,flush=True)
 a={k:(counts[k]+1)/(den[k]+2) for k in QUESTIONS}
 Path('calibration.json').write_bytes(encode(dict(availability=a,counts=counts,den=den,rows=rows)))
 return a

def trial(w,case,arm,avail):
 s=w['snapshot'];scope,ident=location(w,case,arm);q=case['q'];t=time.perf_counter_ns();g,r,paths=enumerate_complete(s,q);initial_graph_ns=time.perf_counter_ns()-t
 pre=paths;asked=[];obs=[];support,status=narrow(paths,obs);steps=[];selection_ops=0;selection_ns=0
 if arm=='static' and support:
  t=time.perf_counter_ns();fixed,n=static_best(paths,avail);selection_ns+=time.perf_counter_ns()-t;selection_ops+=n
 else:fixed=QUESTIONS
 budget=len(QUESTIONS) if arm=='all' else BUDGET
 while status=='ambiguous_paths' and len(asked)<budget:
  t=time.perf_counter_ns()
  if arm=='static' or arm=='all':k=fixed[len(asked)];ops=0
  elif arm=='lookahead':k,ops=lookahead(support,asked,avail,budget-len(asked))
  else:k,ops=rank_gain(support,asked,avail if arm=='calibrated' else {k:1. for k in QUESTIONS})
  sn=time.perf_counter_ns()-t;selection_ns+=sn;selection_ops+=ops
  before=len(support);asked.append(k);t=time.perf_counter_ns();event=observe(w,case,arm,k);write_ns=time.perf_counter_ns()-t;t=time.perf_counter_ns();x=read_obs(w['body'],scope,ident,k);obs.append(x);support,status=narrow(pre,obs);read_ns=time.perf_counter_ns()-t
  independent,st=independently_filter(pre,obs);require(independent==support and st==status,'independent flat exact candidate support mismatch')
  steps.append(dict(question=k,before_count=before,after_count=len(support),status=status,source_observation=x,mutation=event,selector_ops=ops,selector_ns=sn,write_ns=write_ns,source_read_filter_ns=read_ns))
 t=time.perf_counter_ns();f=frame(s,q,scope,ident,asked);raw=encode(f);frame_ns=time.perf_counter_ns()-t
 require(f['status']==status and f['support']==tuple(p.wire() for p in support),'actual current frame mismatch')
 # Strong exact no-cache live path source + all acquired obs re-read, separate index;
 # full proof receiver on one trial of each arm/world below.
 t=time.perf_counter_ns();i=Index(w['body'],w['tag']);gg,rr,flat=enumerate_complete(i,q);oo=tuple(read_obs(w['body'],scope,ident,k) for k in asked);ind,st=independently_filter(flat,oo);direct_ns=time.perf_counter_ns()-t
 require(st==status and ind==support and pre==flat,'independent direct live flat source mismatch')
 proof_ns=None
 if case['i']==0:
  t=time.perf_counter_ns();require(verify(w['body'],w['tag'],q,scope,ident,asked,raw),'independent current receiver mismatch');proof_ns=time.perf_counter_ns()-t
  if arm=='calibrated':Path(f'example-{w["seed"]}.json').write_bytes(raw)
 truth=case['truth'];correct=status=='candidate_only' and len(truth)==1 and support==truth;false=status=='candidate_only' and not correct
 # Cases are correlated within actual source world; explicit per-world counts.
 return dict(case=case['i'],kind=case['kind'],arm=arm,truth=tuple(p.wire() for p in truth),expected_external=case['external'],asked=asked,status=status,pre_count=len(pre),remaining=len(support),correct=correct,false=false,steps=steps,initial_graph_ns=initial_graph_ns,selection_ns=selection_ns,selection_ops=selection_ops,frame_ns=frame_ns,direct_ns=direct_ns,proof_ns=proof_ns,wire_bytes=len(raw),wire_sha=sha256(raw).hexdigest(),source_state=s.state,final_support=tuple(p.wire() for p in support))
def run():
 a=calibrate();allw=[]
 for seed in HELD:
  w=build(seed);records=[]
  for case in w['cases']:
   for arm in ARMS:
    row=trial(w,case,arm,a);records.append(row);print(seed,case['kind'],case['i'],arm,row['pre_count'],row['asked'],row['status'],row['correct'],row['false'],flush=True)
  result=dict(seed=seed,availability=a,records=records,initial_paths=tuple(p.wire() for p in w['paths']),memory=w['snapshot'].memory())
  raw=encode(result);require(len(raw)<500000,'evidence budget');Path(f'world-{seed}.json').write_bytes(raw);allw.append(result)
  print('world complete',seed,flush=True)
if __name__=='__main__':run()
