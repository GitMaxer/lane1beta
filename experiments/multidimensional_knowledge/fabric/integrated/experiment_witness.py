import gzip,json,time,resource,sys,dataclasses
from collections import defaultdict
import numpy as np
from witness_fabric import *
SEEDS=(13201,13207)
def experiment(seed,fn):
 r=np.random.default_rng(seed);f=ScopedWitnessFabric();reference={};events=[];t=time.perf_counter()
 def apply(e):
  s=f.apply(e);k=(e.scope,e.subject,e.witness);reference[k]=s;events.append(dataclasses.asdict(e));return s
 def source(ns,s,w,g,claims):
  return apply(WitnessEvent(ns,f"{s}:{w}",s,w,g,-1,"append",tuple(claims)))
 # 20,000 actual independent witness occurrences, 10,000 opaque identities.
 for i in range(10000):
  ns="A"if i%2==0 else"B";s=f"s{i}";p=int(r.integers(0,8));leaf=int(r.integers(0,32))
  c=(("parent",p),("leaf",leaf));source(ns,s,"v0",f"{s}:g0",c)
  source(ns,s,"v1",f"{s}:g1" if i%7 else f"{s}:g0",c if i%11 else (("parent",ABSENT),("leaf",leaf)))
 build=time.perf_counter()-t;t=time.perf_counter()
 for i in range(0,10000,23):
  ns="A"if i%2==0 else"B";s=f"s{i}";old=reference[ns,s,"v1"]
  apply(WitnessEvent(ns,f"rev:{s}",s,"v1",old.group,0,"retract"if i%2 else"replace",()if i%2 else (("parent",old.claims[-1][1] if old.claims[-1][1]>=0 else 0),)))
 updates=time.perf_counter()-t
 # Independent batch oracle builds groups directly from actual event stream.
 oracle={}
 for e in events:
  k=(e["scope"],e["subject"],e["witness"])
  rev=0 if e["op"]=="append" else oracle[k][0]+1
  oracle[k]=(rev,e["op"]!="retract",tuple(e["claims"]),e["group"],e["event"])
 def scan(ns,s,k):
  rows=[(v,g,w,rev,event)for (scope,sub,w),(rev,active,claims,g,event)in oracle.items()if scope==ns and sub==s and active for field,v in claims if field==k]
  vals=tuple(sorted({a[0]for a in rows}));refs=tuple(sorted((a[2],a[3],a[4])for a in rows));groups=tuple(sorted({a[1]for a in rows}))
  typ="unknown"if not vals else"conflict"if len(vals)>1 else"observed_absence"if vals==(-1,)else"observed"
  return typ,vals,refs,groups
 sample=[(ns:=("A"if (i:=int(r.integers(0,10000)))%2==0 else"B"),f"s{i}",k)for i0 in range(256)for k in ("parent","leaf")]
 t=time.perf_counter();a=[f.claims(*q)for q in sample];index_s=time.perf_counter()-t;t=time.perf_counter();b=[scan(*q)for q in sample];scan_s=time.perf_counter()-t
 assert [dataclasses.astuple(z)for z in a]==b
 for ns in ("A","B"):
  for field,vertices in (("parent",range(-1,8)),("leaf",range(32))):
   for v in vertices:
    expected=tuple(sorted({s for (scope,s,w),(rev,active,claims,g,event)in oracle.items()if scope==ns and active and (field,v)in claims}))
    assert f.lookup(ns,field,v)==expected
 # A separately qualified conditional algebra, fit and qual actual sources,
 # no use of opaque identity or known target during prediction.
 h=f.head("A","law");w=r.integers(0,5,(A,16));w[4]=0
 def law(x):return int(sum(w[i,v]for i,v in enumerate(x))%5)
 xs=[tuple(map(int,x))for x in r.integers(0,16,(512,A))]
 for j,x in enumerate(xs[:384]):
  s=f"law{j}";c=tuple((f"x{i}",v)for i,v in enumerate(x))+(("law",law(x)),)
  source("A",s,"a",s+":g0",c);source("A",s,"b",s+":g1",c);h.enroll(s,"fit"if j<256 else "qual")
 assert h.requalify();qualified=0
 for j,x in enumerate(xs[384:]):
  s=f"q{j}";c=tuple((f"x{i}",v)for i,v in enumerate(x));source("A",s,"a",s+":g0",c)
  assert h.query(s)==("conditional_known_schema",law(x));qualified+=1
 # Contradict a coordinate which does not affect law: a safe conditional
 # output may survive but no observed consensus is fabricated.
 y=xs[384];source("A","q0","b","q0:g1",(("x4",(y[4]+1)%16),))
 assert f.claims("A","q0","x4").kind=="conflict"
 assert h.query("q0")==("conditional_known_schema",law(y))
 # A genuinely relevant alternative has unequal law outputs and must refuse.
 ix=next(i for i in range(A)if any(w[i,v]!=w[i,y[i]]for v in range(16)))
 value=next(v for v in range(16)if w[ix,v]!=w[ix,y[ix]])
 source("A","q0","c","q0:g2",((f"x{ix}",value),));assert h.query("q0")==("unknown",None)
 source("A","q1","b","q1:g1",(("law",law(xs[385])),));source("A","q1","c","q1:g2",(("law",(law(xs[385])+1)%5),))
 assert h.query("q1")==("conflict",None)
 # Duplicate evidence in same group cannot qualify a fit row.
 s="unqualified";c=tuple((f"x{i}",v)for i,v in enumerate(y))+(("law",law(y)),)
 source("A",s,"a",s+":g0",c);source("A",s,"b",s+":g0",c)
 assert f.evidence_row("A",s,"law")is None
 # Contradict a fit source: conditional model becomes stale before any query.
 s="law0";old=f.latest["A",s,"b"];source("A",s,"c",s+":g2",(("law",(law(xs[0])+1)%5),))
 assert h.dirty and h.query("q2")==("unknown",None)
 assert f.evidence_row("A",s,"law")is None
 assert h.requalify() and h.query("q2")==("conditional_known_schema",law(xs[386]))
 apply(WitnessEvent("A","restore:"+s,s,"c",s+":g2",0,"retract"));assert h.dirty
 assert h.requalify() and h.query("q2")==("conditional_known_schema",law(xs[386]))
 # Repeated replay is idempotent and all event receipts retained.
 f2=ScopedWitnessFabric()
 for e in events:
  e=dict(e);e["claims"]=tuple(e["claims"]);f2.apply(WitnessEvent(**e))
 for e in events:
  e=dict(e);e["claims"]=tuple(e["claims"]);f2.apply(WitnessEvent(**e))
 assert len(f2.events)==len(f.events) and f2.latest==f.latest
 with open(fn,"wb") as raw, gzip.GzipFile(filename="",mode="wb",fileobj=raw,mtime=0,compresslevel=5)as fp:
  for e in events:fp.write((json.dumps(e,sort_keys=True,separators=(",",":"))+"\n").encode())
 return dict(seed=seed,events=len(events),subjects=len(f.by_subject),scanned_claims=len(sample),exact_lookup_checks=82,
             conflict_sample=sum(z.kind=="conflict"for z in a),same_group_sample=sum(z.kind=="observed"and z.independent==1 for z in a),qualified_conditional=qualified,
             model_version=h.version,build_s=build,update_s=updates,index_s=index_s,scan_s=scan_s,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":
 for seed in SEEDS:print(json.dumps(experiment(seed,f"witness_w24_{seed}.jsonl.gz"),sort_keys=True),flush=True)
