"""Actual original source-pair calibration; detached grouped read comparison."""
import argparse,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from selected_archive import selected
from diagnose_split import dec,score
from group import solve
BLOCKS=((0,128),(128,384),(384,512),(512,516))
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 C={};P={}
 for d in selected(man,rec,lambda d:d["stage"]in("paired_source_probe","inverse_calibration")):
  if d["stage"]=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  else:assert d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION";P[d["phase"],d["source"]]=d
 assert len(C)==36 and len(P)==72
 keys=sorted(C);Y=[];D=[];targets=[]
 for k in keys:
  pre,post=P["pre",k],P["post",k];c=C[k]
  assert pre["row"]==post["row"]==c["row"] and pre["target"]==post["target"] and pre["target"][0]==c["target"]
  assert pre["positions"]["0"]["feature"]["sha256"]==c["pre_feature_sha"] and post["positions"]["0"]["feature"]["sha256"]==c["post_feature_sha"]
  x=dec(pre["positions"]["0"]["feature"]).astype(np.float64);y=dec(post["positions"]["0"]["feature"]).astype(np.float64);Y.append(y);D.append(x-y);targets.append(int(c["target"]))
 Y=np.stack(Y);D=np.stack(D);A=score(W,Y);Bs=[]
 for l,h in BLOCKS:
  X=np.zeros_like(D);X[:,l:h]=D[:,l:h];Bs.append(score(W,X))
 B=np.stack(Bs,axis=2);assert np.max(np.abs(B.sum(2)-score(W,D)))<1e-10
 records=[];deltas={};old={};ys={}
 for i,k in enumerate(keys):
  j=targets[i];valid=np.arange(W.shape[1])!=j;g=A[i,j]-A[i,valid];S=B[i,j]-B[i,valid]
  grid=np.array([np.min(g+a*S.sum(1))for a in (0.,.25,.5,1.)]);c=C[k];assert np.max(np.abs(grid-c["margins"]))<1e-10
  prev=float(c["alpha"]);oi=int(np.argmax(grid))if max(grid)>grid[0]+1e-4 else 0;assert prev==(0.,.25,.5,1.)[oi]
  old_delta=(prev*D[i]).astype(np.float32);assert old_delta.tobytes()==dec(c["delta"]).tobytes()
  norms=np.array([np.linalg.norm(D[i,l:h])for l,h in BLOCKS]);a,m,opt,ub=solve(g,S,norms)
  use=a if m-grid[oi]>1e-4 else np.full(4,prev)
  d=D[i].copy()
  for a0,(l,h)in zip(use,BLOCKS):d[l:h]*=a0
  d=d.astype(np.float32);assert np.linalg.norm(d.astype(np.float64))<=np.linalg.norm(D[i])+1e-6
  def represented(z):
   v=(torch.from_numpy(Y[i].astype(np.float32))+torch.from_numpy(z))@W;t=float(v[j]);v[j]=-torch.inf;return t-float(v.max())
  m0=represented(old_delta);m1=represented(d)
  if m1<m0:use=np.full(4,prev);d=old_delta.copy();m1=m0
  deltas[k]=d;old[k]=old_delta;ys[k]=j
  records.append(dict(source=k,source_target=j,grid_alpha=prev,group_alpha=use.tolist(),grid_margin=float(grid[oi]),opt_margin=opt,dual_upper=ub,selected_group_margin=m,represented_old=m0,represented_new=m1,changed=(d.tobytes()!=old_delta.tobytes()),old_norm=float(np.linalg.norm(old_delta)),new_norm=float(np.linalg.norm(d)),execution_permitted=False))
 wrappers=[]
 for key,k,b,d,e,x,w,orig in Q:
  assert orig.numpy().tobytes()==old[k].tobytes()
  so=(b+orig)@W;sn=(b+torch.from_numpy(deltas[k]))@W;assert int(so.argmax())==w
  wrappers.append(dict(wrapper=key,source=k,original_winner=w,candidate_winner=int(sn.argmax()),source_target=ys[k],old_source_match=w==ys[k],new_source_match=int(sn.argmax())==ys[k],changed=w!=int(sn.argmax()),execution_permitted=False))
 return dict(seed=seed,records=records,wrappers=wrappers,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 for x in r:
  q=x["records"];w=x["wrappers"];print(x["seed"],"changed",sum(v["changed"]for v in q),"old/new positive",sum(v["represented_old"]>0 for v in q),sum(v["represented_new"]>0 for v in q),"max represented gain",max(v["represented_new"]-v["represented_old"]for v in q),"wrapper changes",[v for v in w if v["changed"]])
if __name__=="__main__":main()
