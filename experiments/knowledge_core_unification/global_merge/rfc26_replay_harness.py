import gc,hashlib,time,resource,json,sys
from pathlib import Path
import rfc26_representable_input_diagnostic as experiment26
import metabolic
p=Path(sys.argv[1])
def sha(f):
 h=hashlib.sha256()
 with f.open("rb")as r:
  while a:=r.read(1048576):h.update(a)
 return h.hexdigest()
def differences(a,b):
    num=[];cat=[]
    def walk(x,y,p=""):
      if type(x)!=type(y):cat.append(p);return
      if isinstance(x,dict):
        if set(x)!=set(y):cat.append(p);return
        for k in x:walk(x[k],y[k],p+"/"+str(k))
      elif isinstance(x,list):
        if len(x)!=len(y):cat.append(p);return
        for i,(a,b) in enumerate(zip(x,y)):walk(a,b,p+"/"+str(i))
      elif isinstance(x,float):
        if x!=y:num.append((p,abs(x-y)))
      elif x!=y:cat.append(p)
    walk(a,b)
    return dict(float_differences=len(num),max_float_delta=max((d for _,d in num),default=0),categorical_differences=cat)
def verify_directory(name,stem,mod,key,count):
 d=p/name
 for f in d.iterdir():print(f.name,f.stat().st_size,sha(f),flush=True)
 f=d/(stem+".json");h=sha(f);raw=f.read_text()
 assert hashlib.sha256(raw.encode()).hexdigest()==h
 expected=json.loads((d/(stem+"-verified.json")).read_text())
 # Standard JSON decoder streams the top-level case array one object at
 # a time; original verifier and all per-case assertions are unchanged.
 prefix=json.dumps(dict(schema=mod.SCHEMA,scope=mod.SCOPE),separators=(",",":"))[:-1]+',"'+key+'":['
 assert raw.startswith(prefix)
 decoder=json.JSONDecoder();pos=len(prefix)
 def cases():
    nonlocal pos
    for i in range(count):
      x,pos=decoder.raw_decode(raw,pos)
      print(json.dumps(dict(stage=name,case=i+1,seed=x["seed"],peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),flush=True)
      yield x
      del x;gc.collect()
      if i+1<count:assert raw[pos]==',';pos+=1
    assert raw[pos:]==']}'
 start=time.monotonic();verified=mod.verify(dict(schema=mod.SCHEMA,scope=mod.SCOPE,**{key:cases()}))
 verified=json.loads(json.dumps(verified,allow_nan=False))  # compare exact JSON representation, tuples become arrays
 print("RESULT",json.dumps(dict(stage=name,exact=verified==expected,differences=differences(verified,expected),
       summary=verified["summary"],qualifications={k:v for k,v in verified.items()if k not in ("rows","summary")},
       raw_sha=h,seconds=time.monotonic()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True),flush=True)
 print('DIAGNOSTIC_NONEXACT_REPLAY',name,'exact',verified==expected,flush=True)
verify_directory("rfc26-primary","rfc26-native",experiment26,"cases",10)
print("SWAP_DIFFERENCES",json.dumps(experiment26.SWAP_REPRESENTATION_DIFFERENCES),flush=True)
gc.collect()
verify_directory("rfc26-s1","rfc26-s1-native",metabolic,"owners",len(metabolic.SEEDS))
print("TERMINAL COMPLETE",flush=True)
