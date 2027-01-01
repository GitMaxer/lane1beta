"""Actual native quarter vs residual W/read mechanisms, conditional STOP only."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y160"))
from factorial import load,score,margin,cosine,dec,sha
from selected_archive import selected
from ziwago.organism.trainer_handoff import data_sha256
def read(folder,stem,seed):
 b=ROOT/folder/"evidence"/stem;man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");chain=Path(str(b)+".chain.json")
 d=load(man,rec,chain,seed);W=d["W"];source={};panel={};held={}
 def want(r):return (r["stage"]=="paired_source_probe"and r["phase"]=="post")or(r["stage"]=="panel"and r["tag"]in("training_probe-pair-post","rehearsal","B"))
 for r in selected(man,rec,want):
  if r["stage"]=="paired_source_probe":
   assert r["authority"] and r["projector_sha"]==data_sha256(W);v=r["positions"]["1"]
   if v["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION":
    assert v["prefix"]==r["target"][:1] and r["decision_ids"][:1]==v["prefix"]and v["target"]==v["winner"]==50256
    x=dec(v["feature"]);assert data_sha256(torch.from_numpy(x))==v["feature_digest"];source[r["source"]]=(x,v)
   else:assert v["status"]=="UNAVAILABLE_ACTUAL_SOURCE_POSITION"and v["feature"]is None
  elif r["tag"]=="training_probe-pair-post":panel[r["key"]]=r
  else:held[r["tag"],r["key"]]=bool(r["exact"])
 assert len(panel)==36 and len(held)==72
 stop={}
 for k,(x,v)in source.items():
  rr=panel[k]["ranks"];assert len(rr)>=2 and rr[1]["eventful"]and rr[1]["position"]==1 and rr[1]["winner"]==50256 and rr[1]["feature_sha256"]==v["feature_digest"]
  raw=base64.b64decode(rr[1]["score_f32_b64"],validate=True);h=hashlib.sha256(raw).hexdigest();assert h==rr[1]["score_f32_sha256"]==v["score_sha"]
  s=(torch.from_numpy(x)@W).numpy();assert sha(s)==h
  t=s.copy();t[50256]=-np.inf;stop[k]=dict(x=x.astype(np.float64),margin=float(s[50256])-float(t.max()))
 d.update(stop=stop,held=held);return d
def run(seed):
 A=read("y136",f"{seed}-stop_quarter",seed);B=read("y158",f"{seed}-stop_residual",seed)
 assert A["W0_sha"]==B["W0_sha"]and A["source_keys"]==B["source_keys"]and A["held_keys"]==B["held_keys"]and np.array_equal(A["source_target"],B["source_target"])and np.array_equal(A["held_target"],B["held_target"])and np.array_equal(A["Q"],B["Q"])and np.array_equal(A["Hb"],B["Hb"])and all(A["held"][k]==B["held"][k]for k in A["held"]if k[0]=="B")
 D={"quarter":A,"residual":B};grid={};G={}
 for k,a in D.items():
  grid[k]={}
  for j,b in D.items():
   Hs=score(a["W"],b["Hf"]);Ms=margin(Hs,A["held_target"]);C=Hs.argmax(1)==A["held_target"]
   G[k,j]=(Ms,C);grid[k][j]=dict(first_correct=int(C.sum()),mean_margin=float(Ms.mean()))
 a,b,c,d=(G[i,j]for i,j in (("quarter","quarter"),("quarter","residual"),("residual","quarter"),("residual","residual")))
 h=[];w=.5*((c[0]-a[0])+(d[0]-b[0]));r=.5*((b[0]-a[0])+(d[0]-c[0]))
 for n,k in enumerate(A["held_keys"]):h.append(dict(key=k,quarter_exact=A["held"]["rehearsal",k],residual_exact=B["held"]["rehearsal",k],W_effect=float(w[n]),read_effect=float(r[n]),quarter_first=bool(a[1][n]),residual_first=bool(d[1][n])))
 keys=sorted(set(A["stop"])&set(B["stop"]));Q=np.stack([A["stop"][k]["x"]for k in keys]);P=np.stack([B["stop"][k]["x"]for k in keys]);S={}
 for j,b in D.items():
  for i,q in (("quarter",Q),("residual",P)):S[j,i]=margin(score(b["W"],q),np.full(len(keys),50256))
 assert max(abs(S["quarter","quarter"]-np.array([A["stop"][k]["margin"]for k in keys])))<3e-5 and max(abs(S["residual","residual"]-np.array([B["stop"][k]["margin"]for k in keys])))<3e-5
 sa,sb,sc,sd=(S[i,j]for i,j in (("quarter","quarter"),("quarter","residual"),("residual","quarter"),("residual","residual")));sw=.5*((sc-sa)+(sd-sb));sr=.5*((sb-sa)+(sd-sc))
 stop=[dict(source=k,original_margin=A["stop"][k]["margin"],new_margin=B["stop"][k]["margin"],W_effect=float(sw[i]),read_effect=float(sr[i]),cosine=cosine(Q[i],P[i]))for i,k in enumerate(keys)]
 teach=[cosine(A["teacher"][k]["x"],B["teacher"][k]["x"])for k in set(A["teacher"])&set(B["teacher"])]
 return dict(seed=seed,raw_hashes={k:v["raw_sha256"]for k,v in D.items()},actual={k:{i:v[i]for i in ("actual_exact","actual_first","actual_EOS","native_chain_updates")}for k,v in D.items()},grid=grid,held=h,gains=sum(x["residual_exact"]and not x["quarter_exact"]for x in h),losses=sum(x["quarter_exact"]and not x["residual_exact"]for x in h),mean_W_effect=float(w.mean()),mean_read_effect=float(r.mean()),held_cos=float(np.mean([cosine(a,b)for a,b in zip(A["Hf"],B["Hf"])])),teacher_cos=float(np.mean(teach)),common_STOP=len(keys),quarter_STOP=len(A["stop"]),residual_STOP=len(B["stop"]),stop_gain=float(np.mean(sd-sa)),stop_W_effect=float(sw.mean()),stop_read_effect=float(sr.mean()),stop=stop,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--seed",type=int,choices=(3803,3809),required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.seed)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print({k:v for k,v in r.items()if k not in("held","stop")})
if __name__=="__main__":main()
