"""Actual archived W chain, same-state selective vs Pareto local direction proof."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128"),str(ROOT/"y194"),str(ROOT/"y208")]
from diagnose_split import sha,dec,score
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
from recovery import Chronology,floor_cap
from direction import choose,margins
def req(v,m):
 if not v:raise RuntimeError(m)
def run(folder,stem):
 b=ROOT/folder/"evidence"/stem;man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text())
 req(proof["status"]in("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS")and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"],"qualified actual archived trajectory")
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;pr={};keys=None;Q=None;y=None;S=None;history=None;updates=[];n=0;last=None;t=None;historical={}
 def apply(M,z,e,g):
  tile=max(1,(4<<20)//(4*M.shape[1]));z=torch.from_numpy(z)
  for lo in range(0,M.shape[0],tile):M[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
 def clone(z,e,g):
  M=W.clone();apply(M,z,e,g);v=margins(score(M,Q),y);return v,sha(M.numpy())
 for d in selected(man,rec,lambda d:d["stage"]in("relation_token_result","full_projector_chunk","all_rival_probe","projector_chain_anchor","margin_guard","writer","terminal")):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"ordered full actual W chunks");W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="all_rival_probe":
   req(d["kind"]=="actual_current_training_probe"and d["source"]not in pr,"actual qualified current row probe");pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"],row=d["row"])
  elif st=="margin_guard"and anchor is None and d["role"]=="ONSET":
   sid=d["lesson_id"].split("-",2)[2];historical[sid]=(dec(d["feature"]).astype(np.float64),d["target"],d["feature"]["sha256"])
  elif st=="projector_chain_anchor":
   req(end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(pr)==36,"exact actual prior projector and current source panel")
   anchor=d;source_keys=sorted(pr);req(set(source_keys)<=set(historical)and all(pr[k]["target"]==historical[k][1]for k in source_keys),"actual last scored teacher view for each same source target")
   Q=np.stack([pr[k]["x"]for k in source_keys]+[historical[k][0]for k in source_keys]);y=np.array([pr[k]["target"]for k in source_keys]*2);keys=["current/"+k for k in source_keys]+["history/"+k for k in source_keys];S=score(W,Q);history=Chronology(keys);history.observe(keys,margins(S,y));last=d["weight_sha"]
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");req(latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None,"exact actual source training position")
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"],"actual score digest")
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;req(sha(e.numpy())==d["native_error_sha"],"independent exact native CE")
   wb=sha(W.numpy());req(wb==d["teacher_w_before"]==last,"actual W before")
   z=dec(d["projected"]);g=d["gain"];ed=e.numpy().astype(np.float64);m=margins(S,y)
   history.observe(keys,m);eligible=history.eligible(keys,m);D=g*np.outer(Q@z.astype(np.float64),ed);pred=margins(S+D,y)
   if pos==0:
    x=dec(d["feature"]);req(np.array_equal(x,z),"native original ONSET direction")
    nsrc=len(source_keys);a0=floor_cap(S[:nsrc],D[:nsrc],y[:nsrc],eligible[:nsrc],.01);a1=floor_cap(S,D,y,eligible,.01)
    req(a1<=a0+1e-10,"two-view scalar cannot increase dose")
    b0=(torch.from_numpy(x)*a0).numpy();b1=(torch.from_numpy(x)*a1).numpy();m0,h0=clone(b0,e,g);m1,h1=clone(b1,e,g)
    f=np.minimum(m,.01);own=source_keys.index(sid);histmask=eligible[nsrc:];curmask=eligible[:nsrc]
    def losses(v,lo,hi):return int(np.sum((v[lo:hi]<f[lo:hi]-3e-5)&eligible[lo:hi])),int(np.sum((v[lo:hi]<=0)&eligible[lo:hi]))
    req(losses(m0,0,nsrc)==(0,0)and losses(m1,0,2*nsrc)==(0,0),"actual represented protected floors")
    q,v,r=choose(x,Q,S,y,ed,g,b1,eligible,pareto=True);m2,h2=clone(q,e,g)
    req(losses(m2,0,2*nsrc)==(0,0)and np.all(m2>=m1-3e-5),"actual cloned dual-view Pareto preservation")
    dot=lambda z:float(x.astype(np.float64)@z.astype(np.float64))
    updates.append(dict(lesson_id=d["lesson_id"],source=sid,weight_before=wb,cur_eligible=int(curmask.sum()),hist_eligible=int(histmask.sum()),single_alpha=a0,double_alpha=a1,single_hist_loss=losses(m0,nsrc,2*nsrc)[0],single_hist_cross=losses(m0,nsrc,2*nsrc)[1],single_teacher=dot(b0),double_teacher=dot(b1),pareto_teacher=dot(q),native_teacher=dot(x),single_own=float(m0[own]-m[own]),double_own=float(m1[own]-m[own]),pareto_own=float(m2[own]-m[own]),single_W_sha=h0,double_W_sha=h1,pareto_W_sha=h2,double_historical_regressions=int(np.sum(m1[nsrc:]<m0[nsrc:]-3e-5)),pareto_historical_regressions=int(np.sum(m2[nsrc:]<m1[nsrc:]-3e-5)),execution_permitted=False))
   apply(W,z,e,g);pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));n+=1
   S=score(W,Q);a=margins(S,y);req(np.max(np.abs(a-pred))<3e-5,"actual original update represented");history.observe(keys,a)
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"actual original scored receipt");pending=None
   else:req(pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no write")
   last=r["w_after"]
  elif st=="terminal":t=d
 req(t["status"]=="COMPLETE"and n==proof["chain_updates"]and pending is None and last==sha(W.numpy()),"exact actual full W chain")
 summary={k:float(sum(v[k]for v in updates))for k in ("single_hist_loss","single_hist_cross","single_teacher","double_teacher","pareto_teacher","native_teacher","single_own","double_own","pareto_own","double_historical_regressions","pareto_historical_regressions")}
 summary["dose_reduced"]=sum(v["double_alpha"]<v["single_alpha"]-1e-8 for v in updates)
 return dict(seed=t["seed"],arm=t["arm"],actual_exact=t["final"]["all"],raw_sha256=proof["raw_sha256"],actual_chain_updates=n,source_keys=source_keys,historical_feature_sha={k:historical[k][2]for k in source_keys},updates=updates,summary=summary,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out=[]
 for seed in (3803,3809):
  for mode,folder,stem in (("stock","y108",f"{seed}-stock"),("sorted","y151",f"{seed}-historical_sorted")):
   v=run(folder,stem);v["mode"]=mode;out.append(v);print(seed,mode,len(v["updates"]),v["summary"],flush=True)
 with a.out.open("x")as f:json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
