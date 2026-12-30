"""R13 full historical detached reexecution with no disk writes.
Exact donor world_records and confirm.run, same code logic as original main;
compare exact observed source packets and compact report, no new training."""
from pathlib import Path
import collections,json,itertools,hashlib,time,resource,gzip
import numpy as np
import adverse_transition_stress as A
import confirm_temporal_bridge as confirm
from source_protocol_common import canonical
class Sink:
 def __init__(self):self.sha=hashlib.sha256();self.size=0
 def write(self,b):self.sha.update(b);self.size+=len(b);return len(b)
 def flush(self):pass

def run(root):
 h=hashlib.sha256();sink=Sink();gz=gzip.GzipFile(filename="",mode="wb",fileobj=sink,mtime=0);results=[];stats=collections.Counter();start=time.monotonic()
 def emit(r):
  b=(canonical(r)+"\n").encode();h.update(b);gz.write(b);stats[r["kind"]]+=1
 for seed,world in itertools.product(A.SEEDS,A.WORLDS):
  rows=A.world_records(seed,world)
  assert (canonical(rows)+"\n").encode()==(root/"r13_adverse"/f"{seed}_{world}_sources.json").read_bytes()
  fitcal=[r for r in rows if r["split"]!="held"];held=[r for r in rows if r["split"]=="held"];cal=[r for r in fitcal if r["split"]=="cal"];fit=[r for r in fitcal if r["split"]=="fit"]
  by=collections.defaultdict(set)
  for r in fit:by[r["first"]].add(tuple(r["y"]))
  conflict=sum(len(v)>1 for v in by.values())/len(by)
  for order in ((0,1),(1,0)):
   matrices={}
   def receive(r):
    emit(dict(world=world,**r))
    if r["kind"]=="panel":matrices[r["mode"],r["phase"]]=np.array(r["operator"])
   try:confirm.run(seed,fitcal,order,receive)
   except RuntimeError as err:
    rec=dict(kind="gate",seed=seed,world=world,order=order,qualified=False,reason="dose_or_structure_refusal",detail=str(err),conflict_fraction=conflict);emit(rec);results.append(rec);continue
   pred={k:A.strict_assess(m,cal)for k,m in matrices.items()}
   final={m:A.counts(pred[m,1])for m in confirm.MODES}
   adapt=final["adaptive"];joint=sum(v["joint"]for v in adapt.values())/len(cal)
   other=max(sum(v["joint"]for v in final[m].values())/len(cal)for m in confirm.MODES if m!="adaptive")
   old={r["id"]:r for r in pred["adaptive",0]if r["domain"]==order[0]};aft={r["id"]:r for r in pred["adaptive",1]if r["domain"]==order[0]}
   oldok=sum(x["joint"]for x in old.values());ret=sum(x["joint"]and aft[k]["joint"]for k,x in old.items())
   gg=collections.defaultdict(list)
   for r in pred["adaptive",1]:gg[r["domain"],r["group"]].append(r)
   group_rates={f"{d}-{g}":sum(x["joint"]for x in z)/len(z)for (d,g),z in gg.items()}
   qualified=conflict<=.10 and all(v["joint"]/v["n"]>=.8 for v in adapt.values())and oldok>0 and ret/oldok>=.9 and joint-other>=.1 and min(group_rates.values())>=.8
   rec=dict(kind="gate",seed=seed,world=world,order=order,qualified=qualified,conflict_fraction=conflict,cal=final,cal_joint=joint,best_other_cal=other,old_cal_correct=oldok,old_cal_retained=ret,cal_group_rates=group_rates);emit(rec)
   hp={m:A.strict_assess(matrices[m,1],held)for m in confirm.MODES};hp0={m:A.strict_assess(matrices[m,0],held)for m in confirm.MODES};metrics={m:A.counts(z)for m,z in hp.items()};oldheld={}
   for m in confirm.MODES:
    b={r["id"]:r for r in hp0[m]if r["domain"]==order[0]};z={r["id"]:r for r in hp[m]if r["domain"]==order[0]}
    oldheld[m]=dict(old_correct=sum(r["joint"]for r in b.values()),old_retained=sum(r["joint"]and z[k]["joint"]for k,r in b.items()))
   emit(dict(kind="held_after_gate",seed=seed,world=world,order=order,qualified=qualified,held=metrics,old_held=oldheld,predictions=hp))
   results.append(dict(rec,held=metrics,old_held=oldheld))
  print(json.dumps(dict(seed=seed,world=world,elapsed_s=time.monotonic()-start)),flush=True)
 gz.close()
 assert (canonical(results)+"\n").encode()==(root/"r13_adverse"/"summary.json").read_bytes()
 print(json.dumps(dict(exact_source_files=12,exact_summary=True,stats=dict(stats),raw_sha256=h.hexdigest(),gzip_sha256=sink.sha.hexdigest(),gzip_bytes=sink.size,
  results=[dict(seed=r["seed"],world=r["world"],order=r["order"],qualified=r["qualified"],conflict_fraction=r["conflict_fraction"],held_adaptive=sum(v["joint"]for v in r.get("held",{}).get("adaptive",{}).values()))for r in results],
  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.monotonic()-start),sort_keys=True),flush=True)
if __name__=="__main__":
 run(Path(__file__).resolve().parents[1]/"blue_hmce_research")
