"""Fresh cross-component trial: observed typed categories select detached learned scalar charts."""
from chart_bridge import *
from knowledge_core import *
from experiment_core import row,c
from benchmark import world,N,NEW,C,K
import json,time,hashlib,gzip
from pathlib import Path
SEEDS=((16031,"shared"),(16039,"mixed"),(16043,"arbitrary"))

def run(seed,kind):
 rng=np.random.default_rng(seed);parent,splits=world(seed,kind)
 core=KnowledgeCore(max_events=100_000);m=Measurements()
 scopes={f"ctx-{i}":i for i in range(C)}
 cats={f"category-{i}":i for i in range(N+NEW)};partners={f"partner-{i}":i for i in range(K)}
 for identity in list(cats)+list(partners)+[f"subject-{i}"for i in range(N+NEW)]:
  core.add_anchor(identity,rng.normal(size=64))
 observed_rows=[];scalar_rows=[]
 def meas(stage_index,stage,subset=None):
  xs,ys=splits[stage][stage_index]
  label=("fit","val","cal")[stage_index]
  for x,y in zip(xs,ys):
   i,j,b=map(int,x)
   if subset is not None and i!=subset:continue
   for w in range(2):
    key=f"{seed}:{i}:{j}:{b}:{label}:{w}"
    ev=Measurement(i,j,b,float(y),key,key+":group",label);m.add(ev);scalar_rows.append(ev.__dict__)
 for i in range(3):meas(i,"old")
 b=ChartBridge(core,scopes,cats,partners,m,parent,seed)
 b.fit(N,C,K);base=b.state.base_digest()
 samples=[]
 for stage in ("old","new"):
  x,y=splits[stage][3]
  for (i,j,p),target in zip(x,y):
   i,j,p=map(int,(i,j,p));scope=f"ctx-{j}";o=f"{stage}-{i}-{j}-{p}";agent=f"subject-{i}";partner=f"partner-{p}";cat=f"category-{i}"
   row(core,scope,o,(agent,partner,cat),observed_rows)
   q=(c(core,scope,"agent",agent,o),c(core,scope,"attribute",partner,o))
   samples.append((stage,scope,o,q,partner,float(target)))
 def get(stage):
  return [(o,b.predict(scope,q,"object",partner),y)for st,scope,o,q,partner,y in samples if st==stage]
 old_before=get("old");new_before=get("new")
 assert all(x[1]["status"]=="UNKNOWN"for x in new_before)
 for cat in range(N,N+NEW):
  for i in range(3):meas(i,"new",cat)
  b.extend(cat)
 old_after=get("old");new_after=get("new")
 # Exact old output and provenance, not merely accuracy.
 assert old_before==old_after and b.state.base_digest()==base
 accepted=[(y,r)for _,r,y in new_after if r["status"]=="CONDITIONAL_PREDICTION"]
 assert all(not r.get("execution_permitted",False)for _,r,_ in new_after)
 # Remove a genuine old fit source: the old model cannot remain authorized.
 m.revoke(scalar_rows[0]["event_id"])
 stale=get("old")
 assert all(x[1]["status"]=="UNKNOWN"and x[1]["reason"]=="stale_chart_evidence"for x in stale)
 return dict(seed=seed,world=kind,old_total=len(old_before),old_same=sum(a==b for a,b in zip(old_before,old_after)),new_total=len(new_before),new_unknown_before=len(new_before),new_admitted=len(accepted),new_rmse=float(np.sqrt(np.mean([(y-r["value"])**2 for y,r in accepted])))if accepted else None,stale_refused=len(stale),raw=dict(measurements=scalar_rows,observed_roles=observed_rows,old_before=old_before,old_after=old_after,new_before=new_before,new_after=new_after,stale=stale,anchor_codes={i:v.tolist()for i,v in core.anchors.mapping().items()},cue_receipts=[[e,list(v)]for e,v in core._cue_receipts.items()]))
if __name__=="__main__":
 t=time.monotonic();xs=[run(*s)for s in SEEDS];raw=Path("core/chart_bridge.raw.json.gz")
 with raw.open("wb")as f,gzip.GzipFile(filename="",fileobj=f,mtime=0,compresslevel=5)as z:z.write(json.dumps(xs,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
 summary=dict(rows=[{k:v for k,v in x.items()if k!="raw"}for x in xs],wall_s=time.monotonic()-t,raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest());Path("core/chart_bridge.results.json").write_text(json.dumps(summary,indent=2,sort_keys=True)+"\n");print(json.dumps(summary,indent=2))
