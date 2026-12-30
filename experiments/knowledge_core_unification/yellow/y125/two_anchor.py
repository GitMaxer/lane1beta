"""Source-only, same-state post-hoc actual-event two-anchor margin guard."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from slab import intervals,margins
from align import choose as align_choose
from joint_relaxed import choose as joint_choose
from audit_chain import dec,score,sha
from ziwago.organism.trainer_handoff import data_sha256

def req(v,m):
 if not v:raise ValueError(m)
def run(raw,chain):
 proof=json.loads(chain.read_text());req(proof["status"]=="INDEPENDENT_Y117_SPLIT_REFRESH_CHAIN_PASS"and proof["execution_permitted"]is False,"complete exact independent chain proof")
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0
 prior={};mid={};anchor=False;midpoint=False;latest=None;stop=None;bank={};R=[];t=None
 for l in raw.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st in ("all_rival_probe","midpoint_probe"):
   k=d["source"];dst=prior if st=="all_rival_probe"else mid
   req(k not in dst and d["kind"]=="actual_current_training_probe","two genuinely observed source features")
   dst[k]=(d,dec(d["feature"]).astype(np.float64))
  elif st=="full_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"exact original W chunk")
   W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   req(not anchor and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W),"actual initial W")
   anchor=True
  elif st=="midpoint_refresh":
   req(anchor and not midpoint and len(prior)==len(mid)==36 and set(prior)==set(mid)and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W),"exact actual midpoint")
   for k in sorted(mid):
    a=prior[k][0];b=mid[k][0]
    req(all(a[z]==b[z]for z in ("source","target","row","pair_id"))and d["prior_features"][k]==a["feature"]["sha256"]and d["observed_features"][k]==b["feature"]["sha256"],"same source owner and witnessed two anchors")
   midpoint=True
  elif st=="all_rival_stop_guard":stop=d
  elif st=="margin_guard":
   wave=int(d["lesson_id"].split("-")[0][4:])
   if wave<=6:continue
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   req(anchor and wave in (7,8)and (wave==7 or midpoint) and latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual scored local event")
   rawscore=base64.b64decode(latest["score_f32_b64"],validate=True)
   req(hashlib.sha256(rawscore).hexdigest()==latest["score_f32_sha256"],"actual score source")
   error=-torch.softmax(torch.tensor(np.frombuffer(rawscore,np.float32).copy()),dim=0);error[d["target"]]+=1.
   req(sha(error.numpy())==d["native_error_sha"]and sha(W.numpy())==d["teacher_w_before"],"exact actual gradient and W before")
   e=error.numpy().astype(np.float64);x=dec(d["feature"]).astype(np.float64);z=dec(d["projected"]);gain=d["gain"]
   if not pos:bank[sid]=(x,d["target"])
   if wave==8:
    keys=sorted(prior) if pos else sorted(set(prior)-{sid})
    P=np.stack([prior[k][1]for k in keys]);C=np.stack([mid[k][1]for k in keys]);Q=np.concatenate((P,C))
    y=np.array([prior[k][0]["target"]for k in keys]);yy=np.tile(y,2);S=score(W,Q)
    m=margins(S,yy);floor=.01 if pos else .05;f=np.clip(m,0.,floor);positive=m>0
    if not pos:
     lo,hi,_,_=intervals(S,yy,e,gain,floor)
     candidate,_,meta=align_choose(x,mid[sid][1],Q,lo,hi);radius=np.linalg.norm(x)
    else:
     req(stop and stop["lesson_id"]==d["lesson_id"],"same actual original STOP direction")
     original=dec(stop["original_direction"]).astype(np.float64);radius=np.linalg.norm(original)
     X=np.stack([a for a,_ in bank.values()]);cols=[b for _,b in bank.values()]
     old=np.sum(X*(W[:,cols].double().numpy()-W[:,50256:50257].double().numpy()).T,axis=1)
     A=gain*(e[cols]-e[50256])[:,None]*X;eligible=old>0;b=np.clip(old,0.,.05)-old
     candidate,_,meta=joint_choose(x,original,Q,S,yy,e,gain,A[eligible],b[eligible],.01)
     req(np.all(A[eligible]@candidate>=b[eligible]-1e-8),"original teacher constraint retained")
    actual=margins(S+gain*np.outer(Q@z.astype(np.float64),e),yy);new=margins(S+gain*np.outer(Q@candidate,e),yy)
    n=len(keys);both=positive[:n]&positive[n:];actual_both=both & (actual[:n]>=f[:n]-1e-8)&(actual[n:]>=f[n:]-1e-8)
    cand_both=both&(new[:n]>=f[:n]-1e-8)&(new[n:]>=f[n:]-1e-8)
    req(np.all(new[positive]>=f[positive]-1e-8)and np.linalg.norm(candidate)<=radius+1e-8,"exact two-anchor represented floor and radius")
    def met(v):
     return dict(old_floor_losses=int(np.sum(positive[:n]&(v[:n]<f[:n]-1e-8))),current_floor_losses=int(np.sum(positive[n:]&(v[n:]<f[n:]-1e-8))),old_crossings=int(np.sum(positive[:n]&(v[:n]<=0))),current_crossings=int(np.sum(positive[n:]&(v[n:]<=0))))
    R.append(dict(source=sid,role=d["role"],gain=gain,protected_anchor_count=int(positive.sum()),both_positive=int(both.sum()),actual_both_surviving=int(actual_both.sum()),candidate_both_surviving=int(cand_both.sum()),actual=met(actual),candidate=met(new),actual_teacher_dot=float(x@z),candidate_teacher_dot=float(x@candidate),actual_current_read_dot=float(mid[sid][1]@z),candidate_current_read_dot=float(mid[sid][1]@candidate),radius=float(radius),actual_norm=float(np.linalg.norm(z)),candidate_norm=float(np.linalg.norm(candidate)),old_current_feature_cosine=float(prior[sid][1]@mid[sid][1]/(np.linalg.norm(prior[sid][1])*np.linalg.norm(mid[sid][1]))),math=meta))
   zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],error),alpha=gain)
   if pos:stop=None
  elif st=="projector_chain":
   req(d["after"]==sha(W.numpy()),"actual reproduced W chain")
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and midpoint and R and H.hexdigest()==proof["raw_sha256"],"complete independently qualified exact native stream")
 return dict(status="EXACT_ACTUAL_EVENT_TWO_ANCHOR_FORECAST",raw_sha256=H.hexdigest(),arm=t["arm"],seed=t["seed"],records=R,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("chain",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw,a.chain)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 R=r["records"];print(r["arm"],len(R),dict(actual_old_losses=sum(x["actual"]["old_floor_losses"]for x in R),actual_current_losses=sum(x["actual"]["current_floor_losses"]for x in R),both=sum(x["both_positive"]for x in R),actual_both=sum(x["actual_both_surviving"]for x in R),candidate_both=sum(x["candidate_both_surviving"]for x in R),actual_teacher=sum(x["actual_teacher_dot"]for x in R),candidate_teacher=sum(x["candidate_teacher_dot"]for x in R),actual_read=sum(x["actual_current_read_dot"]for x in R),candidate_read=sum(x["candidate_current_read_dot"]for x in R)))
if __name__=="__main__":main()
