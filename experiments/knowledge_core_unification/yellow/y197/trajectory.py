"""Actual full-W current source trajectory and local scalar positive caps."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import sha,dec,score,margin
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
def cap(S,D,y,eligible=None):
 n=len(y);i=np.arange(n);m=margin(S,y);positive=m>1e-5
 if eligible is not None:positive &= eligible
 gaps=S[i,y][:,None]-S;slopes=D[i,y][:,None]-D
 active=positive[:,None]&(slopes<0);active[i,y]=False
 if not np.any(active):return 1.
 # Positive margin safety via exact affine full rival inequalities.
 a=float(np.min(np.maximum(gaps[active]-1e-6,0.)/(-slopes[active])))
 return min(1.,max(0.,a-1e-10))
FLOORS=(.001,.01,.025,.05)
def floor_cap(S,D,y,eligible,f):
 i=np.arange(len(y));m=margin(S,y);floor=np.minimum(m,f)
 gaps=S[i,y][:,None]-S;slopes=D[i,y][:,None]-D
 active=eligible[:,None]&(slopes<0);active[i,y]=False
 if not np.any(active):return 1.
 # If a recovered base margin is already smaller than the floor,
 # preserve it (no attempt to increase it by clipping).
 safe=gaps-floor[:,None]
 a=float(np.min(np.maximum(safe[active]-1e-7,0.)/(-slopes[active])))
 return min(1.,max(0.,a-1e-10))
def want(d):
 return d["stage"]in("relation_token_result","full_projector_chunk","all_rival_probe","projector_chain_anchor","margin_guard","writer","terminal","paired_source_probe")or(d["stage"]=="panel"and d["tag"]in("B","rehearsal"))
def run(folder,stem):
 b=ROOT/folder/"evidence"/stem;man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");proof=json.loads(Path(str(b)+".chain.json").read_text())
 assert proof["status"]in("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS")and proof["raw_sha256"]==json.loads(rec.read_text())["raw_sha256"]
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;pr={};keys=None;Q=None;y=None;S=None;initial=None;updates=[];t=None;P={};R={};last=None;ever_nonpositive=None;clone=None
 for d in selected(man,rec,want):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe"and d["source"]not in pr;pr[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"],row=d["row"])
  elif st=="projector_chain_anchor":
   assert end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W)and len(pr)==36
   anchor=d;keys=sorted(pr);Q=np.stack([pr[k]["x"]for k in keys]);y=np.array([pr[k]["target"]for k in keys]);S=score(W,Q);initial=margin(S,y).copy();ever_nonpositive=initial<=0;last=d["weight_sha"]
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"] and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]==last
   z=torch.from_numpy(dec(d["projected"]));g=d["gain"];m=margin(S,y);D=g*np.outer(Q@z.double().numpy(),e.numpy().astype(np.float64));pred=margin(S+D,y)
   a=cap(S,D,y);cf=margin(S+a*D,y);assert not np.any((m>1e-5)&(cf<=0.))
   eligible=ever_nonpositive & (m>1e-5);sel=cap(S,D,y,eligible);sc=margin(S+sel*D,y);assert not np.any(eligible&(sc<=0.)) and sel+1e-12>=a
   F={}
   own=keys.index(sid)
   for f in FLOORS:
    fc=floor_cap(S,D,y,eligible,f);fm=margin(S+fc*D,y);floor=np.minimum(m,f)
    assert np.all(fm[eligible]>=floor[eligible]-1e-9)
    F[str(f)]=dict(cap=fc,own=float(fm[own]-m[own]))
   tile=max(1,(4<<20)//(4*W.shape[1]))
   # One post-hoc actual-current-W clone test of source-only cap.
   if stem=="3803-historical_sorted" and d["lesson_id"]=="wave7-11-train-1-8-giver-1" and d["role"]=="ONSET":
    clone=dict(weight_before=wb,eligible=[keys[i]for i in np.flatnonzero(eligible)],margins_before=m.tolist(),floors={})
    for f in FLOORS:
     fc=F[str(f)]["cap"];fm=margin(S+fc*D,y);CW=W.clone();direction=(z*fc).to(torch.float32)
     for lo in range(0,CW.shape[0],tile):CW[lo:lo+tile].add_(torch.outer(direction[lo:lo+tile],e),alpha=g)
     cm=margin(score(CW,Q),y);assert np.max(np.abs(cm-fm))<3e-5 and np.all(cm[eligible]>=np.minimum(m[eligible],f)-3e-7)
     clone["floors"][str(f)]=dict(weight_after=sha(CW.numpy()),alpha=fc,margins_capped=cm.tolist(),rounding_max=float(np.max(np.abs(cm-fm))))
     del CW
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));A=score(W,Q);after=margin(A,y);delta=float(np.max(np.abs(after-pred)));assert delta<3e-5
   R0=[]
   for i,k in enumerate(keys):
    floor=min(max(m[i],0.),.05)
    R0.append(dict(source=k,before=float(m[i]),after=float(after[i]),cap_after=float(cf[i]),selective_after=float(sc[i]),eligible=bool(eligible[i]),floor=float(floor),floor_loss=bool(m[i]>0 and after[i]<floor-3e-5),crossing=bool(m[i]>0 and after[i]<=0),recovered=bool(m[i]<=0 and after[i]>0)))
   own=keys.index(sid)
   updates.append(dict(lesson_id=d["lesson_id"],source=sid,role=d["role"],records=R0,cap=a,selective_cap=sel,floors=F,eligible_count=int(eligible.sum()),own_actual=float(after[own]-m[own]),own_capped=float(cf[own]-m[own]),own_selective=float(sc[own]-m[own]),native_teacher_gain=g,rounding_max_delta=delta,weight_before=wb,weight_after=pending[-1]));S=A
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
   last=r["w_after"]
  elif st=="panel"and d["tag"]in("B","rehearsal"):
   k=(d["tag"],d["key"]);assert k not in P
   rows=[v["row"]for v in d["scoped"]if v["stage"]=="relation_selected"and v["authority"]]
   assert len(rows)==1
   P[k]=dict(exact=bool(d["exact"]),row=rows[0])
  elif st=="paired_source_probe"and d["phase"]=="post":
   v=d["positions"]["0"];assert d["authority"]and v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"and d["source"]not in R and d["projector_sha"]==data_sha256(W)
   x=dec(v["feature"]);assert data_sha256(torch.from_numpy(x))==v["feature_digest"];R[d["source"]]=(x,d["row"])
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and len(updates)==proof["chain_updates"]and pending is None and last==sha(W.numpy())and len(P)==72 and len(R)==36
 final=margin(S,y);live=margin(score(W,np.stack([R[k][0].astype(np.float64)for k in keys])),y);rows={pr[k]["row"]:k for k in keys}
 held={}
 for k,p in P.items():
  source=rows[p["row"]];assert R[source][1]==p["row"];held["/".join(k)]=dict(source=source,exact=p["exact"],fixed_source_margin=float(final[keys.index(source)]),live_source_margin=float(live[keys.index(source)]))
 by_role={}
 for role in("ONSET","STOP"):
  U=[u for u in updates if u["role"]==role];by_role[role]=dict(updates=len(U),caps_below_one=sum(u["cap"]<1-1e-8 for u in U),scalar_dose=sum(u["cap"]for u in U),actual_cross=sum(r["crossing"]for u in U for r in u["records"]),actual_floor=sum(r["floor_loss"]for u in U for r in u["records"]),selective_caps_below_one=sum(u["selective_cap"]<1-1e-8 for u in U),selective_scalar_dose=sum(u["selective_cap"]for u in U),eligible_cross=sum(r["crossing"]and r["eligible"]for u in U for r in u["records"]),own_selective=sum(u["own_selective"]for u in U),own_actual=sum(u["own_actual"]for u in U),own_capped=sum(u["own_capped"]for u in U),floors={str(f):dict(dose=sum(u["floors"][str(f)]["cap"]for u in U),own=sum(u["floors"][str(f)]["own"]for u in U),clipped=sum(u["floors"][str(f)]["cap"]<1-1e-8 for u in U))for f in FLOORS})
 return dict(seed=t["seed"],arm=t["arm"],raw_sha256=proof["raw_sha256"],W0=anchor["weight_sha"],source_keys=keys,initial=initial.tolist(),final=final.tolist(),actual_final_source=live.tolist(),actual_exact=t["final"]["all"],held=held,by_role=by_role,updates=updates,clone=clone)
def compare(a,b):
 assert a["W0"]==b["W0"]and a["source_keys"]==b["source_keys"]and a["initial"]==b["initial"]and set(a["held"])==set(b["held"])
 gains=[];loss=[]
 for k,v in a["held"].items():
  if not k.startswith("rehearsal/"):continue
  p=b["held"][k];assert p["source"]==v["source"]
  if p["exact"]and not v["exact"]:gains.append(k)
  if v["exact"]and not p["exact"]:
   source=p["source"];idx=b["source_keys"].index(source)
   changes=[dict(lesson=u["lesson_id"],role=u["role"],before=u["records"][idx]["before"],after=u["records"][idx]["after"],cap=u["cap"],cap_after=u["records"][idx]["cap_after"],selective_cap=u["selective_cap"],selective_after=u["records"][idx]["selective_after"])for u in b["updates"]if u["records"][idx]["crossing"]]
   loss.append(dict(key=k,source=source,initial_source_margin=b["initial"][idx],stock_fixed=v["fixed_source_margin"],sorted_fixed=p["fixed_source_margin"],stock_live=v["live_source_margin"],sorted_live=p["live_source_margin"],actual_sorted_crossings=changes))
 return dict(seed=a["seed"],stock=a,sorted=b,gains=gains,losses=loss,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[]
 for seed in(3803,3809):R.append(compare(run("y108",f"{seed}-stock"),run("y151",f"{seed}-historical_sorted")))
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:print(r["seed"],r["stock"]["by_role"],r["sorted"]["by_role"],r["losses"])
if __name__=="__main__":main()
