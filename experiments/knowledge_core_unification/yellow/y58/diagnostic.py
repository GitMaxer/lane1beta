"""Actual native Y47 gradient geometry, not counterfactual acquisition."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
def unpack(r):
 b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
 return np.frombuffer(b,np.float32).reshape(r["shape"]).astype(np.float64)
def read(path):
 h=hashlib.sha256();last=None;R={};terminal=None
 for l in path.open("rb"):
  h.update(l);d=json.loads(l)
  if d["stage"]=="relation_token_result":last=d
  elif d["stage"]=="margin_guard":
   pos=int(d["role"]!="ONSET");key=d["lesson_id"];sid=key.split("-",2)[2];assert last["source"]==sid and last["pos"]==pos and last["eventful"]
   raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert hashlib.sha256(e.numpy().tobytes()).hexdigest()==d["native_error_sha"]
   z=unpack(d["projected"]);g=d["gain"];E=e.numpy().astype(np.float64);assert abs(g*np.linalg.norm(z)*np.linalg.norm(E)-d["native_update_norm"])<3e-6
   X=unpack(d["feature"]);assert (key,pos)not in R
   R[key,pos]=dict(Z=z*g,E=E,X=X,ctx=int(sid.split("-")[1]),target=d["target"])
  elif d["stage"]=="terminal":terminal=d
 assert terminal["status"]=="COMPLETE"
 return R,h.hexdigest(),terminal
def summary(v):
 if not v:return dict(n=0)
 x=np.array([r["cos"]for r in v]);p=np.array([r["population_cos_term"]for r in v]);d=np.array([r["dot"]for r in v])
 return dict(n=len(v),negative=int((x<0).sum()),mean_cos=float(x.mean()),mean_negative_cos=float(np.maximum(-x,0).mean()),mean_negative_dot=float(np.maximum(-d,0).mean()),mean_abs_population_cos=float(np.abs(p).mean()),population_negative=int((p<0).sum()))
def compare(paths):
 allR=[read(p)for p in paths];common=set.intersection(*(set(r)for r,_,_ in allR));out=[]
 for (R,H,t),path in zip(allR,paths):
  pairs=[];records=[];max_error=0.;direct=0
  for wave in range(1,7):
   keys=sorted(k for k in common if k[0].startswith(f"wave{wave}-")and k[1]==0)
   Z=np.stack([R[k]["Z"]for k in keys]);E=np.stack([R[k]["E"]for k in keys]);L=E@E.T
   a=(Z[:,:384]@Z[:,:384].T)*L;b=(Z[:,384:512]@Z[:,384:512].T)*L;c=(Z[:,512:]@Z[:,512:].T)*L;G=(Z@Z.T)*L
   max_error=max(max_error,float(np.max(np.abs(G-a-b-c))));assert max_error<1e-10
   norm=np.sqrt(np.maximum(np.diag(G),0.))
   for i in range(len(keys)):
    for j in range(i+1,len(keys)):
     if norm[i]*norm[j]==0:continue
     ri,rj=R[keys[i]],R[keys[j]];dot=G[i,j];den=norm[i]*norm[j]
     direct0=float(np.dot(Z[i],Z[j])*np.dot(E[i],E[j]));assert abs(dot-direct0)<1e-10;direct+=1
     pairs.append(dict(wave=wave,cross=ri["ctx"]!=rj["ctx"],same_target=ri["target"]==rj["target"],dot=float(dot),cos=float(dot/den),population_cos_term=float(b[i,j]/den)))
  for k in sorted(common):
   x=R[k];z=x["Z"];den=float(z@z);records.append(dict(key=k[0],pos=k[1],population_mass=float(z[384:512]@z[384:512])/den if den else None,feature_population_norm=float(np.linalg.norm(x["X"][384:512]))))
  stats={name:summary([r for r in pairs if cond(r)])for name,cond in (("all",lambda r:True),("cross",lambda r:r["cross"]),("within",lambda r:not r["cross"]),("cross_same_target",lambda r:r["cross"]and r["same_target"]),("cross_different_target",lambda r:r["cross"]and not r["same_target"]))}
  out.append(dict(raw=path.name,raw_sha256=H,arm=t["arm"],seed=t["seed"],actual_scored_total=len(R),common_positions=len(common),common_onsets=sum(k[1]==0 for k in common),gram_direct_checks=direct,block_sum_max_error=max_error,stats=stats,feature_norms=records,execution_permitted=False))
 return out
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=compare(a.raw)
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for r in R:
  print(r["arm"],r["actual_scored_total"],r["common_positions"],r["stats"]["cross"],r["stats"]["cross_different_target"],flush=True)
if __name__=="__main__":main()
