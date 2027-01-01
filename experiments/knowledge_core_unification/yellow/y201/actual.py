"""Exact original source calibration and detached continuous alternative."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from selected_archive import selected
from diagnose_split import dec,score
from continuous import maximize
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
 Y=np.stack(Y);D=np.stack(D);A=score(W,Y);B=score(W,D);records=[];deltas={};old={};ys={}
 for i,k in enumerate(keys):
  j=targets[i];valid=np.arange(W.shape[1])!=j
  g=A[i,j]-A[i,valid];s=B[i,j]-B[i,valid]
  grid=np.array([np.min(g+a*s)for a in (0.,.25,.5,1.)]);c=C[k];assert np.max(np.abs(grid-c["margins"]))<1e-10
  prev=float(c["alpha"]);oi=int(np.argmax(grid))if max(grid)>grid[0]+1e-4 else 0;assert prev==(0.,.25,.5,1.)[oi]
  old_delta=(prev*D[i]).astype(np.float32);assert old_delta.tobytes()==dec(c["delta"]).tobytes()
  a,m,ub=maximize(g,s)
  lp=linprog([0.,-1.],A_ub=np.stack((-s,np.ones_like(s)),axis=1),b_ub=g,bounds=[(0.,1.),(None,None)],method="highs")
  assert lp.success and abs(-lp.fun-m)<1e-8 and -lp.fun<=ub+1e-9
  use=a if m-grid[oi]>1e-4 else prev;d=(use*D[i]).astype(np.float32)
  # Direct represented source margin; don't misstate FP64 bound as native FP32 exactness.
  def represented(z):
   v=(torch.from_numpy(Y[i].astype(np.float32))+torch.from_numpy(z))@W;t=float(v[j]);v[j]=-torch.inf;return t-float(v.max())
  m0=represented(old_delta);m1=represented(d);assert m1>=m0-3e-5
  deltas[k]=d;old[k]=old_delta;ys[k]=j
  records.append(dict(source=k,source_target=j,grid_alpha=prev,continuous_alpha=a,chosen_alpha=use,grid_margin=float(grid[oi]),opt_margin=m,optimal_upper=ub,lp_error=float(abs(-lp.fun-m)),represented_old=m0,represented_new=m1,changed=(d.tobytes()!=old_delta.tobytes()),execution_permitted=False))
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
  print(x["seed"],"changed",[v for v in x["records"]if v["changed"]],"wrapper changes",[v for v in x["wrappers"]if v["changed"]])
if __name__=="__main__":main()
