"""Recompute selected scientific aggregates directly from sealed actual raw."""
from pathlib import Path
import gzip,json,hashlib
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parent
def read(rel,summary):
 p=ROOT/rel;s=json.loads((ROOT/summary).read_text());assert hashlib.sha256(p.read_bytes()).hexdigest()==s["raw_sha256"];return json.loads(gzip.open(p,"rb").read()),s
a,s=read("core/results.raw.json.gz","core/results.json")
q=[q for r in a for q in r["observed"]["queries"]]
assert sum(x["expected"]==x["observed"]for x in q)==s["observed"]["grounded_correct"]==288
assert sum(x["expected"]==x["blind"]for x in q)==s["observed"]["contextblind_correct"]==147
assert sum(x["candidate_expected"]==x["tensor_candidate"]for x in q)==288
c=[t for r in a for t in r["conditional"]["tests"]];assert sum(x["expected"]==x["value"] and x["kind"]=="conditional_known_schema"for x in c)==384
t=[t for r in a for t in r["transport"]["test"]]
for attr,key in (("pred","transport_mean_error"),("source_code","transport_mean_identity_error"),("reverse","transport_mean_reversed_error")):
 got=np.mean([np.linalg.norm(np.array(x[attr])-np.array(x["target"]))for x in t]);assert np.isclose(got,s[key],atol=1e-14)
b,bc=read("core/chart_bridge.raw.json.gz","core/chart_bridge.results.json")
for r,report in zip(b,bc["rows"],strict=True):
 z=r["raw"];same=sum(x==y for x,y in zip(z["old_before"],z["old_after"],strict=True));assert same==report["old_same"]
 assert all(x[1]["status"]=="UNKNOWN"for x in z["new_before"])
 adm=[(x[1]["value"],x[2])for x in z["new_after"]if x[1]["status"]=="CONDITIONAL_PREDICTION"];assert len(adm)==report["new_admitted"]
 if adm:assert np.isclose(np.sqrt(np.mean([(x-y)**2 for x,y in adm])),report["new_rmse"],atol=1e-14)
 assert all(x[1]["status"]=="UNKNOWN"and x[1]["reason"]=="stale_chart_evidence"for x in z["stale"])
a2,sa=read("core/atlas_bridge.raw.json.gz","core/atlas_bridge.results.json")
for r,sr in zip(a2,sa["rows"],strict=True):
 p=r["raw"]["predictions"];assert sum(x["lookup"]==x["expected"]and x["complete"]for x in p)==sr["exact_queries"]
 assert np.isclose(np.mean([(x["sparse"]-x["target"])**2 for x in p]),sr["MSE"],atol=1e-14)
 assert all(not x["authority"]for x in p)
p,cs=read("ca3/fiber_native_results.raw.json.gz","ca3/fiber_native_results.json")
for mode,r in cs["summary"].items():
 rows=[x for q in p for x in q["records"]if x["mode"]==mode];assert len(rows)==r["pair_count"]
 for noise,v in r["by_noise"].items():
  z=[(x,q["bank"])for q in rows for x in q["trials"]if x["noise"]==float(noise)]
  for f in ("pre","post","sham"):
   n=0
   for x,bank in z:
    a=np.asarray(x[f],dtype=np.float32);bits=a.astype(bool)if np.all((a==0)|(a==1))else a>=a.mean()
    scores=[(bits==np.asarray(b,dtype=bool)).mean()for b in bank];m=scores[x["owner"]]-scores[1-x["owner"]]
    assert m==x[f+"_margin"],(mode,noise,f,m,x[f+"_margin"])
    n+=m>0
   assert int(n)==v[f]
print(json.dumps({"status":"PASS","observed_queries":len(q),"conditional_queries":len(c),"transport_candidates":len(t),"chart_old_exact":sum(x["old_same"]for x in bc["rows"]),"atlas_address_queries":sum(x["exact_queries"]for x in sa["rows"]),"native_role_fiber_pairs":sum(x["pair_count"]for x in cs["summary"].values()),"receipt_hashes_verified":4},indent=2))
