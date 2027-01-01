import json,time,tracemalloc
from pathlib import Path
from corroborate import *
from provider25 import *
from provisional import choose_provisional
from bench25 import mode
from experiments.knowledge_core_unification.hkb.contract import encode,require
avail={tuple(k):v for k,v in json.loads(Path('calibration.json').read_bytes())['availability']}
def prof(fn):
 tracemalloc.start();t=time.perf_counter_ns();x=fn();ns=time.perf_counter_ns()-t;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop();return x,dict(ns=ns,peak=peak)
out=[]
for seed in (76401,76403,76409):
 w,boot=prof(lambda:build(seed,ARMS+('strict_provisional',)));s=w['snapshot'];c=w['cases'][0];paths=w['paths'];reg=w['registry'];domains=reg.current(w['body'])
 for arm in ARMS+('strict_provisional',):
  policy=mode(arm)
  q,select=prof(lambda: static_plan(paths,avail,domains) if arm=='strict_static' else choose_provisional(paths,(),(),avail,domains,CAP) if arm=='strict_provisional' else choose(paths,(),(),avail,domains,policy,CAP))
  a=q[0][0] if arm=='strict_static' else q[0];event,write=prof(lambda:observe(w,c,arm,a));scope,ident=location(w,c,arm)
  x,fr=prof(lambda:encode(frame(s,c['q'],reg,scope,ident,(a,),policy)))
  valid,recv=prof(lambda:verify(w['body'],w['tag'],c['q'],reg,scope,ident,(a,),policy,x));require(valid,'current receiver')
  out.append(dict(seed=seed,arm=arm,selection=select,write=write,proof=fr,receiver=recv,source_boot=boot,first_action=a,selector_ops=q[1],wire_bytes=len(x),receipt_writes=event['writes']));print(seed,arm,select,write,fr,recv,flush=True)
Path('profile.json').write_bytes(encode(out))
