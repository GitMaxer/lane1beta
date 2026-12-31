import gc,hashlib,time,resource,json,math,sys
from pathlib import Path
import numpy as np
from experiment27 import assess,summarize,research_decision,shadow,SCHEMA,SCOPE,DEV,HOLD
import experiment27_batch_qualification as opt
from transport_query_all import query_all as shared,query_all_reference as repeated,_ordinary
import sys
p=Path(sys.argv[1])
raw=(p/"rfc27-native.json").read_text()
assert hashlib.sha256(raw.encode()).hexdigest()=="a8121987d7123a63b3a6553ce3f0335f7728ecf0da8549bc0ef513b75bd126dd"
official=json.loads((p/"rfc27-native-verified.json").read_text())
prefix=json.dumps(dict(schema=SCHEMA,scope=SCOPE),separators=(",",":"))[:-1]+',"owners":['
assert raw.startswith(prefix)
dec=json.JSONDecoder();pos=len(prefix);rows=[];checked=[]
def shadow_query(m,U):
    assert _ordinary(m,U)
    a=repeated(m,U);b=shared(m,U)
    assert list(a)==list(b) and all(a[k].dtype==b[k].dtype and a[k].shape==b[k].shape and a[k].tobytes()==b[k].tobytes()for k in a)
    checked.append(dict(batch=len(U),features=next(iter(a.values())).shape[1],maps=len(a),values=sum(v.size for v in a.values())))
    return b
opt.query_all=shadow_query
for i,seed in enumerate(DEV+HOLD):
    x,pos=dec.raw_decode(raw,pos)
    assert x["seed"]==seed
    before=time.monotonic();a=assess(x);t1=time.monotonic()-before
    before=time.monotonic();b=opt.assess(x);t2=time.monotonic()-before
    assert a==b
    rows.append(a);del x,a,b;gc.collect()
    print(json.dumps(dict(seed=seed,exact_local_reports=True,original_wall_s=t1,shadowed_optimized_wall_s=t2,
            verified_array_calls=len(checked),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
    if i+1<len(DEV+HOLD):assert raw[pos]==',';pos+=1
assert raw[pos:]==']}'
summary=summarize(rows)
local=dict(summary=summary,decision=research_decision(summary),rows=rows,shadow=shadow(rows),
           arms=sum(r["arms"]for r in rows),ticks=sum(r["ticks"]for r in rows),runtime_promotion=False)
different=[];numeric=[]
def walk(x,y,path=""):
    if type(x)!=type(y):different.append((path,type(x).__name__,type(y).__name__));return
    if isinstance(x,dict):
        if set(x)!=set(y):different.append((path,"keys","keys"));return
        for k in x:walk(x[k],y[k],path+"/"+str(k))
    elif isinstance(x,list):
        if len(x)!=len(y):different.append((path,"length","length"));return
        for i,(a,b) in enumerate(zip(x,y)):walk(a,b,path+"/"+str(i))
    elif isinstance(x,float):
        if x!=y:numeric.append((path,abs(x-y)))
    elif x!=y:different.append((path,"categorical","categorical"))
walk(local,official)
print(json.dumps(dict(terminal="COMPLETE",arms=local["arms"],ticks=local["ticks"],exact_local_original_optimized=True,
      checks=checked,array_comparisons=sum(v["maps"]for v in checked),numeric_values=sum(v["values"]for v in checked),
      local_vs_official_nonfloat_differences=different,local_vs_official_float_differences=len(numeric),
      local_vs_official_max_float_delta=max((d for _,d in numeric),default=0),
      summary=summary,decision=local["decision"],shadow=local["shadow"],
      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True),flush=True)
