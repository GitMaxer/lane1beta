"""Exact observed sparse cue union at one actual native SWR window."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y129"))
from audit_apical import arr,audit_step

def req(v,m):
 if not v:raise ValueError(m)
def run(raw,proof):
 H=hashlib.sha256();E=[];pending=[];cb=[];t=None
 with raw.open("rb")as f:
  for l in f:
   H.update(l);d=json.loads(l);st=d["stage"]
   if st=="actual_apical_sparse_update":pending.append(d)
   elif st=="actual_swr_callback":
    req(len(pending)==2,"actual paired source callback")
    for x in pending:audit_step(x,d);E.append(x)
    cb.append(d);pending=[]
   elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and len(E)==8 and len(cb)==4 and not pending and proof["status"]=="INDEPENDENT_Y129_APICAL_SPARSE_CHAIN_PASS"and H.hexdigest()==proof["raw_sha256"],"complete independently qualified actual sparse stream")
 V=E[0]["active_tokens"];gain=E[0]["replay_gain"];K=[(d["source"],d["position"])for d in E];req(len(set(K))==8 and all(d["active_tokens"]==V and d["replay_gain"]==gain and d["tick"]==E[0]["tick"]for d in E),"one actual native window and vocab")
 indices=[arr(d["rows"]).tolist()for d in E];union=sorted(set().union(*map(set,indices)));ix={row:i for i,row in enumerate(union)}
 old=[torch.stack([arr(r)for r in d["weights_before"]])for d in E];new=[torch.stack([arr(r)for r in d["weights_after"]])for d in E];dr=[arr(d["drives"])for d in E]
 # Each union row begins at its first actual before receipt, since prior
 # events not addressing it left it unchanged (runtime exact scope audit).
 baseline=torch.empty((len(union),len(V)),dtype=torch.float32);seen=set()
 for j,rows in enumerate(indices):
  for i,r in enumerate(rows):
   if r not in seen:baseline[ix[r]]=old[j][i];seen.add(r)
 W=baseline.clone();states=[W.clone()];I=[torch.tensor([ix[r]for r in rows])for rows in indices]
 for j in range(len(E)):
  req(torch.equal(W[I[j]],old[j]),"exact actual sparse union row chain")
  W[I[j]]=new[j];states.append(W.clone())
 # Reuse actual row ordering and native sparse score precision for each cue.
 scores=torch.stack([torch.stack([(dr[i]@A[I[i]])*float(gain)for i in range(len(E))])for A in states]).double().numpy()
 target=np.array([d["target_col"]for d in E]);m=np.empty(scores.shape[:2]);winner=scores.argmax(-1)
 for j,S in enumerate(scores):
  z=S.copy();y=z[np.arange(len(E)),target].copy();z[np.arange(len(E)),target]=-np.inf;m[j]=y-z.max(axis=1)
 for i,d in enumerate(E):
  a=-torch.softmax(torch.tensor(scores[i,i],dtype=torch.float32),dim=0);a[d["target_col"]]+=1.
  req(torch.equal(a,arr(d["error"])),"exact actual observed cue score/CE at own transition")
 records=[]
 for j in range(len(E)):
  delta=scores[j+1]-scores[j]
  for i in range(len(E)):
   overlap=len(set(indices[i])&set(indices[j]));own=i==j
   if overlap==0:req(np.array_equal(scores[j+1,i],scores[j,i]),"no sparse overlap no logit effect")
   records.append(dict(from_source=K[j][0],from_position=K[j][1],to_source=K[i][0],to_position=K[i][1],same_source=K[j][0]==K[i][0],same_target=bool(target[j]==target[i]),own=own,overlap=overlap,jaccard=overlap/len(set(indices[i])|set(indices[j])),margin_before=float(m[j,i]),margin_after=float(m[j+1,i]),margin_delta=float(m[j+1,i]-m[j,i]),max_logit_delta=float(np.max(np.abs(delta[i]))),positive_crossing_lost=bool(m[j,i]>0 and m[j+1,i]<=0)))
 rr=[dict(source=d["source"],position=d["position"],target=d["target"],initial_margin=float(m[0,i]),own_before=float(m[i,i]),own_after=float(m[i+1,i]),final_margin=float(m[-1,i]),initial_top1=V[int(winner[0,i])],final_top1=V[int(winner[-1,i])])for i,d in enumerate(E)]
 return dict(status="EXACT_ACTUAL_SPARSE_APICAL_CUE_UNION_GRAPH",raw_sha256=H.hexdigest(),seed=t["seed"],actual_tick=E[0]["tick"],unique_rows=len(union),addressed_rows=sum(map(len,indices)),active_vocab=len(V),actual_native_updates=len(E),union_weights_exact=True,full_matrix_reconstruction=False,cues=rr,interactions=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("proof",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw,json.loads(a.proof.read_text()))
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 B=r["interactions"];cross=[x for x in B if not x["same_source"]];print(dict(rows=r["unique_rows"],addresses=r["addressed_rows"],vocab=r["active_vocab"],own_gain=[x["margin_delta"]for x in B if x["own"]],cross_nonzero=sum(x["overlap"]>0 for x in cross),cross_losses=sum(x["margin_delta"]<0 for x in cross),cross_positive_lost=sum(x["positive_crossing_lost"]for x in cross),correct_initial=sum(x["initial_top1"]==x["target"]for x in r["cues"]),correct_final=sum(x["final_top1"]==x["target"]for x in r["cues"])))
if __name__=="__main__":main()
