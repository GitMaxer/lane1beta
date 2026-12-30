"""Actual native previous gradients, current shortlist W; detached forecast."""
import argparse,base64,hashlib,json,random
from pathlib import Path
import numpy as np
import torch
from coreset import gram,choose
from selection import choose as benefit,margins,utility
def unpack(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,np.float32).reshape(r["shape"]).astype(np.float64)
def run(path):
 h=hashlib.sha256();hist={};last=None;snap=None;seed=None
 for l in path.open("rb"):
  h.update(l);d=json.loads(l)
  if d["stage"]=="start":seed=d["seed"]
  elif d["stage"]=="relation_token_result":last=d
  elif d["stage"]=="margin_guard":
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]!="ONSET");assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert hashlib.sha256(e.numpy().tobytes()).hexdigest()==d["native_error_sha"]
   hist.setdefault(sid,{})[pos]=(unpack(d["feature"]),unpack(d["projected"]),e.numpy().astype(np.float64),d["gain"],d["target"])
  elif d["stage"]=="risk_snapshot":snap=d;break
 assert snap and len(hist)==36 and all(set(x)=={0,1}for x in hist.values())
 K=sorted(hist);Z=np.array([[hist[s][p][1]for p in (0,1)]for s in K]);E=np.array([[hist[s][p][2]for p in (0,1)]for s in K]);g=np.array([[hist[s][p][3]for p in (0,1)]for s in K]);G=gram(Z,E,g)
 # Verify selected independent dense dot blocks without huge materialization.
 ref=np.zeros_like(G)
 for i in range(len(K)):
  for j in range(len(K)):
   ref[i,j]=sum(float(np.dot(Z[i,p],Z[j,q]))*float(np.dot(E[i,p],E[j,q]))*g[i,p]*g[j,q]for p in(0,1)for q in(0,1))
 err=float(np.max(np.abs(G-ref)));assert err<1e-10
 ids=[c["token"]for c in snap["candidate_columns"]];M=np.stack([unpack(c["weight"])for c in snap["candidate_columns"]],axis=1);X=np.stack([hist[s][0][0]for s in K]);S=X@M;y=np.array([ids.index(hist[s][0][4])for s in K]);m=margins(S,y);assert np.max(np.abs(m-[snap["risk"][s]["margin"]for s in K]))<1e-10
 C=np.array([int(s.split("-")[1])for s in K]);D=np.array([sum(g[j,p]*np.outer(X@Z[j,p],E[j,p,ids])for p in(0,1))for j in range(len(K))]);old=C<2
 co=choose(G,K,C,[0,1],6,"old");ca=choose(G,K,C,[0,1],6,"all")
 be=benefit(K,S,y,D,C)["chosen"];rng=random.Random(seed+7241)
 random_seq=[];risk_seq=[]
 for c in(0,1):
  pool=[s for s,a in zip(K,C)if a==c];random_seq.append(rng.sample(pool,6));risk_seq.append(sorted(pool,key=lambda s:(-snap["risk"][s]["risk"],s))[:6])
 def flatten(q):return [s for row in zip(*q)for s in row]
 def stats(ch):
  q=np.zeros(len(K));q[[K.index(s)for s in ch]]=1.
  mm=margins(S+np.sum(D[q>0],axis=0),y)
  metrics={}
  for n,mask in (("old",old),("new",~old)):
   metrics[n]=dict(before=int(((m>0)&mask).sum()),after=int(((mm>0)&mask).sum()),lost=int(((m>0)&(mm<=0)&mask).sum()),mean_delta=float((mm-m)[mask].mean()))
  ro=old.astype(float)*12/old.sum()-q;ra=np.ones(len(K))*12/len(K)-q
  return dict(chosen=ch,relative_old_gradient_residual=float((ro@G@ro)/( (ro+q)@G@(ro+q))),relative_all_gradient_residual=float((ra@G@ra)/((ra+q)@G@(ra+q))),utility_gain=utility(S+np.sum(D[q>0],axis=0),y,m)-utility(S,y,m),metrics=metrics)
 result={mode:stats(ch)for mode,ch in (("coreset_old",co["chosen"]),("coreset_all",ca["chosen"]),("benefit",be),("risk",flatten(risk_seq)),("random",flatten(random_seq)))}
 return dict(raw=path.name,prefix_sha256=h.hexdigest(),seed=seed,full_vocabulary=E.shape[-1],native_rank_one_factors=72,gram_checks=G.size,gram_max_delta=err,dense_gradient_bytes_equivalent=len(K)*Z.shape[-1]*E.shape[-1]*8,gram_bytes=G.nbytes,results=result,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  for k,o in r["results"].items():print(r["seed"],k,"old residual",o["relative_old_gradient_residual"],"all residual",o["relative_all_gradient_residual"],"utility",o["utility_gain"],o["metrics"],flush=True)
if __name__=="__main__":main()
