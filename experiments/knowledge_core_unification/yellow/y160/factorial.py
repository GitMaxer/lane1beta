"""Cross-arm actual native W/read factorial, no simulated physical trajectory."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y135"),str(ROOT/"y128")]
from diagnose_split import sha,dec,score,margin,read_panel
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
def want(d):
 return d["stage"]in ("full_projector_chunk","projector_chain_anchor","relation_token_result","margin_guard","writer","all_rival_probe","paired_source_probe","dose_padding","terminal")or(d["stage"]=="panel"and d["tag"]in ("B","rehearsal"))
def load(manifest,receipt,proof_path,seed=3809):
 rec=json.loads(receipt.read_text());proof=json.loads(proof_path.read_text())
 assert proof["status"]in ("INDEPENDENT_Y86_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y136_STOP_QUARTER_CHAIN_PASS","INDEPENDENT_Y140_CURRENT_READ_CHAIN_PASS","INDEPENDENT_Y158_STOP_RESIDUAL_CHAIN_PASS")and rec["raw_sha256"]==proof["raw_sha256"]
 W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;last=None;latest=None;E={};Q={};R={};P={};t=None;real_errors=[]
 for d in selected(manifest,receipt,want):
  st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);anchor=d
  elif st=="all_rival_probe":
   assert d["kind"]=="actual_current_training_probe"and d["source"]not in Q;Q[d["source"]]=dict(x=dec(d["feature"]).astype(np.float64),target=d["target"],row=d["row"])
  elif st=="paired_source_probe":
   k=(d["phase"],d["source"]);assert k not in R and d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"
   v=d["positions"]["0"];x=dec(v["feature"]);assert data_sha256(torch.from_numpy(x))==v["feature_digest"]and d["projector_sha"]==data_sha256(W)
   R[k]=dict(x=x.astype(np.float64),target=d["target"][0],row=d["row"])
  elif st=="panel"and d["tag"]in ("B","rehearsal"):
   k=(d["tag"],d["key"]);assert k not in P;P[k]=read_panel(d)
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");k=(sid,pos)
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"]and pending is None and k not in E
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   actual=torch.from_numpy(np.frombuffer(raw,np.float32).copy());e=-torch.softmax(actual,dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   x=torch.from_numpy(dec(d["feature"]));z=torch.from_numpy(dec(d["projected"]));g=d["gain"]
   err=float(((x@W)-actual).abs().max());real_errors.append(err);assert err<3e-5
   tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=g)
   after=sha(W.numpy());pending=(d["lesson_id"],d["role"],wb,after)
   E[k]=dict(x=x.numpy().astype(np.float64),z=z.numpy().astype(np.float64),g=g,e=e.numpy().astype(np.float64),target=d["target"])
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
   last=r["w_after"]
  elif st=="dose_padding":assert pending is None and d["projector_sha"]==data_sha256(W)
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and t["seed"]==seed and len(E)==proof["chain_updates"]and pending is None and last==sha(W.numpy())and len(Q)==36 and len(R)==len(P)==72
 K=sorted(Q);held=sorted(k for tag,k in P if tag=="B")
 X=np.stack([Q[k]["x"]for k in K]);Z=np.stack([R["post",k]["x"]for k in K]);y=np.array([Q[k]["target"]for k in K])
 assert all(np.array_equal(Q[k]["x"],R["pre",k]["x"])and Q[k]["target"]==R["pre",k]["target"]==R["post",k]["target"]and Q[k]["row"]==R["pre",k]["row"]==R["post",k]["row"]for k in K)
 Hb=np.stack([P["B",k]["x"]for k in held]);Hf=np.stack([P["rehearsal",k]["x"]for k in held]);yt=np.array([P["B",k]["target"]for k in held]);assert all(P["B",k]["target"]==P["rehearsal",k]["target"]for k in held)
 score_final=score(W,Hf);observed=np.stack([P["rehearsal",k]["scores"]for k in held]);err=float(np.max(np.abs(score_final-observed)));assert err<3e-5 and np.array_equal(score_final.argmax(1),[int(p.argmax())for p in observed])
 return dict(W=W,W0_sha=anchor["weight_sha"],W1_sha=last,Q=X,R=Z,source_target=y,source_keys=K,held_keys=held,Hb=Hb,Hf=Hf,held_target=yt,actual_first=sum(P["rehearsal",k]["first_correct"]for k in held),actual_exact=sum(P["rehearsal",k]["exact"]for k in held),actual_EOS=sum(P["rehearsal",k]["learned_EOS"]for k in held),teacher=E,raw_sha256=rec["raw_sha256"],native_chain_updates=len(E),actual_score_max_error=err,teacher_native_score_error=max(real_errors))
def cosine(a,b):
 return float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))if np.linalg.norm(a)*np.linalg.norm(b)>0 else None
def run(root,seed=3809,names=None):
 if names is None: names={"stock":("y108","3809-stock"),"quarter":("y136","3809-stop_quarter"),"q5":("y140","3809-global_q5"),"q6":("y140","3809-global_q6")}
 D={}
 for name,(folder,stem)in names.items():
  b=root/folder/"evidence"/stem
  D[name]=load(Path(str(b)+".native.parts.json"),Path(str(b)+".archive.json"),Path(str(b)+".chain.json"),seed)
 S=D["stock"];assert all(r["W0_sha"]==S["W0_sha"]and r["source_keys"]==S["source_keys"]and r["held_keys"]==S["held_keys"]and np.array_equal(r["source_target"],S["source_target"])and np.array_equal(r["held_target"],S["held_target"])and np.array_equal(r["Q"],S["Q"])and np.array_equal(r["Hb"],S["Hb"])for r in D.values())
 grids={};results={};source_grids={}
 for w,wr in D.items():
  grids[w]={};results[w]={};source_grids[w]={}
  for q,qr in D.items():
   Hs=score(wr["W"],qr["Hf"]);Ms=margin(Hs,S["held_target"]);C=Hs.argmax(1)==S["held_target"]
   Ss=score(wr["W"],qr["R"]);Msrc=margin(Ss,S["source_target"]);Cs=Ss.argmax(1)==S["source_target"]
   grids[w][q]=(Ms,C);source_grids[w][q]=(Msrc,Cs)
   results[w][q]=dict(first_correct=int(C.sum()),mean_margin=float(Ms.mean()),source_correct=int(Cs.sum()),source_mean_margin=float(Msrc.mean()))
 for k in D:assert results[k][k]["first_correct"]==D[k]["actual_first"]
 effects={}
 for name in (k for k in D if k!="stock"):
  h=[]
  for i,key in enumerate(S["held_keys"]):
   a=grids["stock"]["stock"];b=grids["stock"][name];c=grids[name]["stock"];d=grids[name][name]
   m00,m01,m10,m11=(q[0][i]for q in (a,b,c,d));t0,t1,t2,t3=(bool(q[1][i])for q in (a,b,c,d))
   weight=.5*((m10-m00)+(m11-m01));read=.5*((m01-m00)+(m11-m10));assert abs(weight+read-(m11-m00))<1e-10
   gain=t3 and not t0;loss=t0 and not t3
   if gain:kind="both"if t1 and t2 else "read_only"if t1 else "W_only"if t2 else "interaction"
   elif loss:kind="both"if not t1 and not t2 else "read_only"if not t1 else "W_only"if not t2 else "interaction"
   else:kind="unchanged"
   h.append(dict(key=key,m00=float(m00),m01=float(m01),m10=float(m10),m11=float(m11),W_effect=float(weight),read_effect=float(read),gain=gain,loss=loss,kind=kind,actual_stock=t0,actual_other=t3))
  teachers=[]
  for k in sorted(set(S["teacher"])&set(D[name]["teacher"])):
   a=S["teacher"][k];b=D[name]["teacher"][k];assert a["target"]==b["target"]
   teachers.append(dict(source=k[0],position=k[1],teacher_x_cos=cosine(a["x"],b["x"]),direction_cos=cosine(a["z"],b["z"]),error_cos=cosine(a["e"],b["e"]),gain_stock=a["g"],gain_other=b["g"]))
  counts={event:{kind:sum(r[event]and r["kind"]==kind for r in h)for kind in ("W_only","read_only","both","interaction")}for event in ("gain","loss")}
  effects[name]=dict(case_classification=counts,mean_W_effect=float(np.mean([r["W_effect"]for r in h])),mean_read_effect=float(np.mean([r["read_effect"]for r in h])),mean_abs_W_effect=float(np.mean([abs(r["W_effect"])for r in h])),mean_abs_read_effect=float(np.mean([abs(r["read_effect"])for r in h])),mean_held_read_cos=float(np.mean([cosine(a,b)for a,b in zip(S["Hf"],D[name]["Hf"])])),mean_current_source_read_cos=float(np.mean([cosine(a,b)for a,b in zip(S["R"],D[name]["R"])])),common_teacher_positions=len(teachers),mean_teacher_x_cos=float(np.mean([v["teacher_x_cos"]for v in teachers])),teacher=teachers,held=h)
 return dict(status="EXACT_CROSS_ARM_NATIVE_READ_WEIGHT_FACTORIAL",seed=seed,raw_hashes={k:r["raw_sha256"]for k,r in D.items()},W0_sha=S["W0_sha"],W1_sha={k:r["W1_sha"]for k,r in D.items()},actual={k:{i:r[i]for i in ("actual_first","actual_exact","actual_EOS","native_chain_updates","actual_score_max_error","teacher_native_score_error")}for k,r in D.items()},grids=results,effects=effects,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(ROOT)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["grids"],{k:{m:v[m]for m in ("case_classification","mean_W_effect","mean_read_effect","mean_teacher_x_cos")}for k,v in r["effects"].items()})
if __name__=="__main__":main()
