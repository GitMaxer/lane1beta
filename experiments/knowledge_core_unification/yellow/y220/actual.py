"""Actual archived W chain, same-state selective vs Pareto local direction proof."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128"),str(ROOT/"y194"),str(ROOT/"y208"),str(ROOT/"y211"),str(ROOT/"y212"),str(ROOT/"y209"),str(ROOT/"y214"),str(ROOT/"y215"),str(ROOT/"y219")]
from diagnose_split import sha,dec,score
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
from recovery import Chronology,floor_cap
from direction import choose,margins
from numerical import certify
from tracker import exact_norms,advance,tracked_errors
from shortcut_prewrite import propose
from prewrite import envelope
from opportunity import optimize
TEACHER="direct"
def compact_propose(S,Q,y,x,e,g,eligible,upper):
 base,r=propose(S,Q,y,x,e,g,eligible,upper)
 z,o=optimize(S,Q,y,x,e,g,eligible,upper,teacher=TEACHER)
 m,l,h=envelope(S,Q,y,e,g,z,upper)
 return z,dict(**{**r,"candidate_margin":m.tolist(),"candidate_lower":l.tolist(),"teacher_dot":o["teacher_dot"],"mode":"opportunity" if o["accepted"] else r["mode"]},opportunity=o)
import time
def req(v,m):
 if not v:raise RuntimeError(m)
def run(folder,stem):
 b=ROOT/folder/"evidence"/stem;man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text())
 req(proof["status"]in("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS")and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"],"qualified actual archived trajectory")
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;pr={};keys=None;Q=None;y=None;S=None;history=None;updates=[];n=0;last=None;t=None;upper=None;norm_checks=[]
 def apply(M,z,e,g):
  tile=max(1,(4<<20)//(4*M.shape[1]));z=torch.from_numpy(z)
  for lo in range(0,M.shape[0],tile):M[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
 def clone(z,e,g):
  M=W.clone();apply(M,z,e,g);T=score(M,Q);v=margins(T,y);return v,sha(M.numpy()),T
 def verify_numeric(z,e,g,T,f,eligible):
  Z=z.astype(np.float64);E=e.numpy();t0=time.perf_counter_ns()
  err=tracked_errors(upper,z,E,g,Q);D=g*np.outer(Q@Z,E.astype(np.float64));r=certify(S,D,y,f,eligible,err);elapsed=(time.perf_counter_ns()-t0)/1e6
  ideal=S+D;actual_err=np.abs(T-ideal)
  req(np.all(actual_err<=err),"conservative full native actual logit error bound violated")
  i=np.arange(len(y));md=np.abs((T[i,y,None]-T)-(ideal[i,y,None]-ideal))
  req(np.all(md<=r["margin_error_bound"]),"conservative actual full-rival margin error bound violated")
  mreal=margins(T,y);req(not r["tolerant"]or (np.all(mreal[eligible]>=f[eligible]-3e-5)and np.all(mreal[eligible]>0)),"no false tolerant floor certificate")
  req(not r["strict"]or np.all(mreal[eligible]>=f[eligible]),"no false strict floor certificate")
  return dict(strict=r["strict"],tolerant=r["tolerant"],active=int(eligible.sum()),max_observed_score_error=float(actual_err.max()),max_observed_margin_error=float(md.max()),max_score_error_bound=float(err.max()),max_ratio=float(np.max(actual_err/err)),active_lower_slack=float(np.min(r["row_lower"][eligible]-f[eligible]))if eligible.any()else None,elapsed_ms=elapsed)
 for d in selected(man,rec,lambda d:d["stage"]in("relation_token_result","full_projector_chunk","all_rival_probe","projector_chain_anchor","margin_guard","writer","terminal")):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   req(d["left"]==end and d["right"]==min(end+4096,50257),"ordered full actual W chunks");W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="all_rival_probe":
   req(d["kind"]=="actual_current_training_probe"and d["source"]not in pr,"actual qualified current row probe");pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"],row=d["row"])
  elif st=="projector_chain_anchor":
   req(end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(pr)==36,"exact actual prior projector and current source panel")
   anchor=d;keys=sorted(pr);Q=np.stack([pr[k]["x"]for k in keys]);y=np.array([pr[k]["target"]for k in keys]);S=score(W,Q);history=Chronology(keys);history.observe(keys,margins(S,y));last=d["weight_sha"];upper=exact_norms(W.numpy())
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");req(latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None,"exact actual source training position")
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"],"actual score digest")
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;req(sha(e.numpy())==d["native_error_sha"],"independent exact native CE")
   wb=sha(W.numpy());req(wb==d["teacher_w_before"]==last,"actual W before")
   z=dec(d["projected"]);g=d["gain"];ed=e.numpy().astype(np.float64);m=margins(S,y)
   history.observe(keys,m);eligible=history.eligible(keys,m);D=g*np.outer(Q@z.astype(np.float64),ed);pred=margins(S+D,y)
   if pos==0:
    x=dec(d["feature"]);req(np.array_equal(x,z),"native original ONSET direction")
    alpha=floor_cap(S,D,y,eligible,.01);base=(torch.from_numpy(x)*alpha).numpy();bm,bhash,T0=clone(base,e,g)
    f=np.minimum(m,.01);req(np.all(bm[eligible]>=f[eligible]-3e-5)and np.all(bm[eligible]>0),"actual cloned scalar source floors")
    own=keys.index(sid)
    variants={};timings={}
    for name,fn in (("direct",propose),("compact",compact_propose))if len(updates)%2==0 else (("compact",compact_propose),("direct",propose)):
     t0=time.perf_counter_ns();variants[name]=fn(S,Q,y,x,e.numpy(),g,eligible,upper);timings[name]=(time.perf_counter_ns()-t0)/1e6
    q,r=variants["direct"];proposal_ms=timings["direct"];cq,cr=variants["compact"]
    am,wh,T=clone(q,e,g);numeric=verify_numeric(q,e,g,T,f,eligible)
    req(np.all(am[eligible]>=f[eligible]-3e-5)and np.all(am[eligible]>0)and np.all(am>=bm-3e-5),"independent actual candidate clone matches pre-write certificate")
    req(np.all(np.linalg.norm(q.astype(np.float64))<=np.linalg.norm(x.astype(np.float64))+1e-7),"bounded represented candidate")
    req(np.all(am>=np.array(r["candidate_lower"])-1e-10)and np.all(bm<=np.array(r["scalar_upper"])+1e-10),"actual source clone envelope")
    cam,cwh,CT=clone(cq,e,g)
    req(np.all(cam[eligible]>=f[eligible]-3e-5)and np.all(cam[eligible]>0)and np.all(cam>=bm-3e-5),"compact actual candidate source floor")
    req(np.all(cam>=np.array(cr["candidate_lower"])-1e-10)and np.all(bm<=np.array(cr["scalar_upper"])+1e-10),"compact actual source envelope")
    req(np.all(cam>=am-3e-5)and not np.any((am>0)&(cam<=0)),"candidate actual reference safety")
    op=(m<=0)&(pred>m+1e-5);target=np.minimum(.01,pred)
    op_actual=dict(rows=int(op.sum()),scalar_deficit=float(np.maximum(0,target[op]-bm[op]).sum()),direct_deficit=float(np.maximum(0,target[op]-am[op]).sum()),candidate_deficit=float(np.maximum(0,target[op]-cam[op]).sum()),native_crossings=int(np.sum(op&(pred>0))),scalar_crossings=int(np.sum(op&(bm>0))),direct_crossings=int(np.sum(op&(am>0))),candidate_crossings=int(np.sum(op&(cam>0))))
    compact=dict(**cr,actual_opportunity=op_actual,cloned_W_sha=cwh,cloned_margin=cam.tolist(),cloned_cross=int(np.sum((m>0)&(cam<=0))),cloned_scalar_regressions=int(np.sum(cam<bm-3e-5)),cloned_own_gain=float(cam[own]-m[own]),relative_direct_regressions=int(np.sum(cam<am-3e-5)),proposal_ms=timings["compact"],same_direction=bool(np.array_equal(q,cq)))
    updates.append(dict(lesson_id=d["lesson_id"],source=sid,weight_before=wb,eligible=[keys[i]for i in np.flatnonzero(eligible)],margins_before=m.tolist(),scalar_alpha=alpha,scalar_W_sha=bhash,scalar_dot=float(x.astype(np.float64)@base.astype(np.float64)),native_dot=float(x.astype(np.float64)@x.astype(np.float64)),scalar_own_gain=float(bm[own]-m[own]),scalar_cross=int(np.sum((m>0)&(bm<=0))),scalar_margins=bm.tolist(),candidate=dict(**r,cloned_W_sha=wh,cloned_margin=am.tolist(),cloned_cross=int(np.sum((m>0)&(am<=0))),cloned_scalar_regressions=int(np.sum(am<bm-3e-5)),cloned_own_gain=float(am[own]-m[own]),numeric=numeric,proposal_ms=proposal_ms),compact=compact,execution_permitted=False))
   t0=time.perf_counter_ns();upper=advance(upper,z,e.numpy(),g);us=(time.perf_counter_ns()-t0)/1e6
   apply(W,z,e,g)
   actual_upper=exact_norms(W.numpy());req(np.all(actual_upper<=upper),"incremental whole-column norm certificate violated")
   norm_checks.append(dict(lesson_id=d["lesson_id"],role=d["role"],max_abs_slack=float(np.max(upper-actual_upper)),max_ratio=float(np.max(upper/np.maximum(actual_upper,1e-300))),maintenance_ms=us))
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));n+=1
   S=score(W,Q);a=margins(S,y);req(np.max(np.abs(a-pred))<3e-5,"actual original update represented");history.observe(keys,a)
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:req(pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]),"actual original scored receipt");pending=None
   else:req(pending is None and r["w_before"]==r["w_after"]==sha(W.numpy()),"actual eventless no write")
   last=r["w_after"]
  elif st=="terminal":t=d
 req(t["status"]=="COMPLETE"and n==proof["chain_updates"]and pending is None and last==sha(W.numpy()),"exact actual full W chain")
 q=[v["candidate"]for v in updates]
 summary=dict(better=sum(z["teacher_dot"]>v["scalar_dot"]+1e-8 for z,v in zip(q,updates)),scalar_dot=sum(v["scalar_dot"]for v in updates),native_dot=sum(v["native_dot"]for v in updates),candidate_dot=sum(z["teacher_dot"]for z in q),scalar_own=sum(v["scalar_own_gain"]for v in updates),candidate_own=sum(z["cloned_own_gain"]for z in q),scalar_cross=sum(v["scalar_cross"]for v in updates),candidate_cross=sum(z["cloned_cross"]for z in q),candidate_scalar_regressions=sum(z["cloned_scalar_regressions"]for z in q),numeric_tolerant=sum(z["numeric"]["tolerant"]for z in q),selected_modes={k:sum(z["mode"]==k for z in q)for k in ("scalar","pareto","dual")},median_proposal_ms=float(np.median([z["proposal_ms"]for z in q])))
 return dict(seed=t["seed"],arm=t["arm"],actual_exact=t["final"]["all"],raw_sha256=proof["raw_sha256"],actual_chain_updates=n,source_keys=keys,updates=updates,summary=summary,norm_checks=norm_checks,execution_permitted=False)
def main():
 global TEACHER
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--teacher",choices=("direct","scalar"),required=True);a=p.parse_args();TEACHER=a.teacher;torch.set_num_threads(1);out=[]
 for seed in (3803,3809):
  for mode,folder,stem in (("stock","y108",f"{seed}-stock"),("sorted","y151",f"{seed}-historical_sorted")):
   v=run(folder,stem);v["mode"]=mode;v["teacher_floor"]=TEACHER;out.append(v);print(seed,mode,len(v["updates"]),v["summary"],flush=True)
 with a.out.open("x")as f:json.dump(out,f,sort_keys=True,indent=2);f.write("\n")
if __name__=="__main__":main()
