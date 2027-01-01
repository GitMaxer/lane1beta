import json,time,tracemalloc
from pathlib import Path
from active import *
from fixtures import *
from experiments.knowledge_core_unification.hkb.contract import encode,require
avail=json.loads(Path('calibration.json').read_bytes())['availability']
def prof(fn):
 tracemalloc.start();t=time.perf_counter_ns();x=fn();ns=time.perf_counter_ns()-t;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return x,dict(ns=ns,peak=peak)
out=[]
for seed in (75301,75303,75309):
 w,boot=prof(lambda:build(seed));s=w['snapshot'];c=w['cases'][0];paths=w['paths']
 for arm in ARMS:
  q,select=prof(lambda: (QUESTIONS[0],0) if arm=='all' else static_best(paths,avail) if arm=='static' else lookahead(paths,(),avail,BUDGET) if arm=='lookahead' else rank_gain(paths,(),avail if arm=='calibrated' else {k:1. for k in QUESTIONS}))
  k=q[0][0] if arm=='static' else q[0];event,write=prof(lambda:observe(w,c,arm,k));scope,ident=location(w,c,arm)
  x,fr=prof(lambda:encode(frame(s,c['q'],scope,ident,(k,))))
  valid,recv=prof(lambda:verify(w['body'],w['tag'],c['q'],scope,ident,(k,),x));require(valid,'current receiver')
  out.append(dict(seed=seed,arm=arm,selection=select,write=write,proof=fr,receiver=recv,source_boot=boot,first_question=k,selector_ops=q[1],wire_bytes=len(x),receipt_writes=event['writes']));print(seed,arm,select,write,fr,recv,flush=True)
Path('profile.json').write_bytes(encode(out))
