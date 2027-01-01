"""Actual source-only alternative direction grid and packed CPU gate."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from selected_archive import selected
from diagnose_split import dec,score
from qualified_read import Binding,Bank,build_record,CPUScoreLease
from qualified_read.codec import pack,upper_norm
from qualified_read.certificate import summary_bounds
from qualified_read.score import raw_sha
BLOCKS=((0,128),(128,384),(384,512),(512,516))
ALPHAS=(0.,.25,.5,1.);CODECS=("int4","int8","fp16","fp32")
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 C={};P={}
 for d in selected(man,rec,lambda d:d["stage"]in("paired_source_probe","inverse_calibration")):
  if d["stage"]=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  else:assert d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION";P[d["phase"],d["source"]]=d
 assert len(C)==36 and len(P)==72
 keys=sorted(C);Y=[];D=[];targets=[];bindings={}
 for k in keys:
  pre,post=P["pre",k],P["post",k];c=C[k]
  assert pre["row"]==post["row"]==c["row"] and pre["target"]==post["target"] and pre["target"][0]==c["target"]
  assert pre["positions"]["0"]["feature"]["sha256"]==c["pre_feature_sha"] and post["positions"]["0"]["feature"]["sha256"]==c["post_feature_sha"]
  x=dec(pre["positions"]["0"]["feature"]).astype(np.float64);y=dec(post["positions"]["0"]["feature"]).astype(np.float64);Y.append(y);D.append(x-y);targets.append(int(c["target"]))
  # Exact acquired row and feature digest; synthetic fact digest only for
  # isolated numeric lease testing, not native FactPermit issuance.
  bindings[k]=Binding(c["row"],k,c["post_feature_sha"],hashlib.sha256((k+":"+str(c["row"])).encode()).hexdigest())
 Y=np.stack(Y);D=np.stack(D);A=score(W,Y);Bs=[]
 for l,h in BLOCKS:
  X=np.zeros_like(D);X[:,l:h]=D[:,l:h];Bs.append(score(W,X))
 B=np.stack(Bs,axis=2);assert np.max(np.abs(B.sum(2)-score(W,D)))<1e-10
 prior=next(x for x in json.loads((ROOT/"y203"/"actual.json").read_text())if x["seed"]==seed);G={v["source"]:v for v in prior["records"]}
 wn=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 results={}
 for arm in ("group_lp","transition_grid"):
  records=[];deltas={};old={};ys={};entries=[]
  for i,k in enumerate(keys):
   j=targets[i];valid=np.arange(W.shape[1])!=j;g=A[i,j]-A[i,valid];S=B[i,j]-B[i,valid]
   grid=np.array([np.min(g+a*S.sum(1))for a in ALPHAS]);c=C[k];assert np.max(np.abs(grid-c["margins"]))<1e-10
   prev=float(c["alpha"]);oi=int(np.argmax(grid))if max(grid)>grid[0]+1e-4 else 0;assert prev==ALPHAS[oi]
   old_delta=(prev*D[i]).astype(np.float32);assert old_delta.tobytes()==dec(c["delta"]).tobytes()
   family="original"
   if arm=="group_lp":use=np.array(G[k]["group_alpha"],np.float64);family="group"
   else:
    # Deterministic source-only ordering, original wins ties.
    use=np.full(4,prev);best=float(grid[oi]);opts=[]
    for name,p in (("transition",np.array([0.,1.,0.,0.])),("transition_rate",np.array([0.,1.,0.,1.]))):
     for a0 in ALPHAS:
      coef=p*a0;v=float(np.min(g+S@coef));opts.append((v,name,a0,coef))
    for v,name,a0,coef in opts:
     if v>best+1e-4:best=v;use=coef;family=name
   d=D[i].copy()
   for a0,(l,h)in zip(use,BLOCKS):d[l:h]*=a0
   d=d.astype(np.float32);assert np.linalg.norm(d.astype(np.float64))<=np.linalg.norm(D[i])+1e-6
   base=torch.from_numpy(Y[i].astype(np.float32))
   def represented(z):
    v=(base+torch.from_numpy(z))@W;t=float(v[j]);v[j]=-torch.inf;return t-float(v.max())
   m0=represented(old_delta);m1=represented(d)
   if m1<m0:use=np.full(4,prev);d=old_delta.copy();m1=m0;family="original"
   if arm=="group_lp":assert abs(m1-G[k]["represented_new"])<1e-6
   binding=bindings[k]
   if not np.count_nonzero(d):record=build_record(binding,d,"fp32");codec="signed_zero"
   else:
    for mode in CODECS:
     e=pack(binding,d,mode);dec0=e.decode();z=base+torch.from_numpy(dec0.copy());s=(z@W).numpy()
     cert=summary_bounds(base.numpy(),dec0,e.error_bound,z.numpy(),s,W.numpy(),wn,limit=0)["global_cert"]
     if cert or mode==CODECS[-1]:break
    record=build_record(binding,d,mode);assert record.packed==e;codec=mode
   entries.append(record);deltas[k]=d;old[k]=old_delta;ys[k]=j
   records.append(dict(source=k,source_target=j,grid_alpha=prev,alpha=use.tolist(),family=family,represented_old=m0,represented_new=m1,changed=(d.tobytes()!=old_delta.tobytes()),codec=codec,old_norm=float(np.linalg.norm(old_delta)),new_norm=float(np.linalg.norm(d)),execution_permitted=False))
  owner=object();rev=raw_sha(W);ep=(1,);bank=Bank(owner,rev,ep,entries);lease=CPUScoreLease(owner,W,list(range(W.shape[1])),rev,ep,bank);wrappers=[]
  for key,k,b,d,e,x,w,orig in Q:
   assert orig.numpy().tobytes()==old[k].tobytes()
   so=(b+orig)@W;sn=(b+torch.from_numpy(deltas[k]))@W;assert int(so.argmax())==w
   r=lease.score(owner,W,rev,ep,bindings[k],b);assert r is not None
   cand=int(sn.argmax());packed=int(r.scores.argmax());assert not r.allowed or cand==packed
   wrappers.append(dict(wrapper=key,source=k,original_winner=w,candidate_winner=cand,packed_winner=packed,source_target=ys[k],old_source_match=w==ys[k],new_source_match=cand==ys[k],packed_source_match=packed==ys[k],changed=w!=cand,numeric_allowed=r.allowed,numeric_exact=r.exact,execution_permitted=False))
  lease.close();payload_new=bank.payload_bytes;bank.close()
  results[arm]=dict(records=records,wrappers=wrappers,payload=payload_new,baseline_payload=payload,execution_permitted=False)
 return dict(seed=seed,results=results,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 for x in r:
  for arm,y in x["results"].items():
   q=y["records"];w=y["wrappers"];print(x["seed"],arm,"changed",sum(v["changed"]for v in q),"old/new positive",sum(v["represented_old"]>0 for v in q),sum(v["represented_new"]>0 for v in q),"payload",y["baseline_payload"],y["payload"],"allowed",sum(v["numeric_allowed"]for v in w),"source winner",sum(v["old_source_match"]for v in w),sum(v["new_source_match"]for v in w),sum(v["packed_source_match"]for v in w),"wrapper changes",[v for v in w if v["changed"]])
if __name__=="__main__":main()
