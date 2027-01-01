"""Fresh same-runner cohort observable and owner parity, explicit separate."""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
def load(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
pair=load("stock_pairs_y108",ROOT/"y108"/"audit_pairs.py")
obs=load("observable_pairs_y136",ROOT/"y136"/"audit_observable.py")
baseline=load("observable_baseline_y136",ROOT/"y136"/"compare_observable.py")
def dump(path,d):
 with path.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
def read(path):
 H=hashlib.sha256();P={};F=[]
 with path.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l)
   if baseline.want(d):F.append(d)
   if d["stage"]=="panel"and d["tag"]in ("B","rehearsal"):
    k=d["tag"],d["key"];assert k not in P;P[k]=d
 assert len(P)==72
 return H.hexdigest(),baseline.parse(F),P
def main():
 p=argparse.ArgumentParser();p.add_argument("stock",type=Path);p.add_argument("quarter",type=Path);p.add_argument("--dest",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);a.dest.mkdir(parents=True,exist_ok=True)
 s=a.dest/"3823-stock.pairs.json";q=a.dest/"3823-stop_quarter.observable.json"
 if not s.exists():dump(s,pair.audit(a.stock,a.stock))
 if not q.exists():dump(q,obs.audit(a.quarter,a.stock,s))
 h,A,P=read(a.stock);j,B,Q=read(a.quarter);x,anchors,st,risk,w,sel=A;y,anchors2,st2,risk2,w2,sel2=B
 assert st["seed"]==st2["seed"]==3823 and st["owner"]==st2["owner"] and all(v==st2[k]for k,v in st.items()if k!="arm")and risk==risk2 and w==w2 and sel["chosen"]==sel2["chosen"]
 assert all(all(anchors[i][k]==anchors2[i][k]for k in anchors[i]if k!="owner")for i in anchors)
 assert set(x)==set(y)and all(x[k][0]==y[k][0]for k in x)
 owner_equal={tag:sum(k[0]==tag and x[k][1]==y[k][1]for k in x)for tag in ("A","B","training_probe-2","training_probe-pair-pre")}
 wave_equal={str(i):anchors[i]["owner"]==anchors2[i]["owner"]for i in anchors}
 base={k for t,k in P if t=="B"and P[t,k]["exact"]};assert base=={k for t,k in Q if t=="B"and Q[t,k]["exact"]}
 end={k for t,k in P if t=="rehearsal"and P[t,k]["exact"]};end2={k for t,k in Q if t=="rehearsal"and Q[t,k]["exact"]}
 R=dict(status="EXACT_Y150_SAME_RUNNER_OBSERVED_COHORT",stock_raw_sha256=h,quarter_raw_sha256=j,seed=3823,observable_panel_count=len(x),all_six_fields_exact=True,initial_full_owner_exact=True,wave_owner_exact=wave_equal,panel_owner_exact=owner_equal,complete_cross_owner_baseline=all(wave_equal.values())and sum(owner_equal.values())==126,common_current_projector_exact=True,owner_hashes=[dict(wave=i,stock=anchors[i]["owner"],quarter=anchors2[i]["owner"])for i in anchors],B_exact=len(base),stock_final=len(end),quarter_final=len(end2),stock_retained=len(base&end),quarter_retained=len(base&end2),stock_recovered=sorted(end-base),quarter_recovered=sorted(end2-base),quarter_unique_gain=sorted(end2-end),quarter_unique_loss=sorted(end-end2),execution_permitted=False)
 dump(a.dest/"3823-cohort.json",R);print(R)
if __name__=="__main__":main()
