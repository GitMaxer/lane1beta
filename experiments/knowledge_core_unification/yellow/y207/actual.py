"""Fresh previously unused source owner, detached preregistered transition test."""
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"y176"),str(ROOT/"y206"),str(ROOT/"y160")]
from factorial import load,sha,dec,selected
from qualified_read import Binding,SourcePair,CPUScoreLease,calibrate
from qualified_read.score import raw_sha
from transition import calibrate_transition_bank,calibrate_transition
from ziwago.organism.trainer_handoff import data_sha256
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 b=ROOT/"y184/evidence/3823-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json");chain=Path(str(b)+".chain.json")
 proof=json.loads(Path(str(b)+".inverse.json").read_text());archive=json.loads(rec.read_text());assert proof["status"]=="INDEPENDENT_Y143_NATIVE_INVERSE_PASS" and archive["status"]=="EXACT_BOUNDED_ORIGINAL_RAW_ARCHIVE"and proof["raw_sha256"]==archive["raw_sha256"]
 donor=load(man,rec,chain,3823);W=donor["W"];assert donor["raw_sha256"]==proof["raw_sha256"]
 C={};P={};R={};A={}
 for d in selected(man,rec,lambda d:d["stage"]in("paired_source_probe","inverse_calibration")or(d["stage"]=="inverse_actual_read"and d["mode"]=="source_calibrated")or(d["stage"]=="panel"and d["tag"]=="source_calibrated")):
  st=d["stage"]
  if st=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  elif st=="paired_source_probe":assert d["authority"] and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION";P[d["phase"],d["source"]]=d
  elif st=="inverse_actual_read":A.setdefault(d["source"],[]).append(d)
  else:assert d["key"]not in R;R[d["key"]]=d
 assert len(C)==36 and len(P)==72 and len(A)==len(R)==36
 pairs=[];bindings={}
 for k in sorted(C):
  pre,post=P["pre",k],P["post",k];c=C[k]
  assert pre["row"]==post["row"]==c["row"] and pre["target"]==post["target"] and pre["target"][0]==c["target"]
  assert pre["positions"]["0"]["feature"]["sha256"]==c["pre_feature_sha"] and post["positions"]["0"]["feature"]["sha256"]==c["post_feature_sha"]
  b0=Binding(c["row"],k,c["post_feature_sha"],hashlib.sha256((k+":"+str(c["row"])).encode()).hexdigest());bindings[k]=b0
  pairs.append(SourcePair(b0,int(c["target"]),dec(pre["positions"]["0"]["feature"]),dec(post["positions"]["0"]["feature"])))
 old,alpha,m,_=calibrate(W.numpy(),pairs);old_d={}
 for i,pair in enumerate(pairs):
  k=pair.binding.source;c=C[k];assert alpha[i]==c["alpha"]and old[i].tobytes()==dec(c["delta"]).tobytes() and np.max(np.abs(m[:,i]-c["margins"]))<1e-10
  old_d[k]=old[i]
 owner=object();rev=raw_sha(W);ep=(1,);bank,report=calibrate_transition_bank(owner,W,rev,ep,pairs);new,report2=calibrate_transition(W,pairs)
 assert all(r["delta_sha"]==q["delta_sha"]and r["alpha"]==q["alpha"]for r,q in zip(report,report2))
 delta={p.binding.source:new[i]for i,p in enumerate(pairs)};lease=CPUScoreLease(owner,W,list(range(W.shape[1])),rev,ep,bank);wr=[]
 for k,p in R.items():
  rank=p["ranks"][0];matches=[v for v in A[k]if data_sha256(torch.from_numpy(dec(v["actual"])))==rank["feature_sha256"]];assert matches
  v=matches[0];source=v["calibration_source"];b0=bindings[source];assert v["row"]==b0.row and v["current_fact"] and v["eventful"]
  assert old_d[source].tobytes()==dec(v["delta"]).tobytes()
  base=torch.from_numpy(dec(v["base"]));old_score=(base+torch.from_numpy(old_d[source]))@W;assert sha(old_score.numpy())==rank["score_f32_sha256"]and int(old_score.argmax())==rank["winner"]
  target=int(C[source]["target"]);assert target==rank["target"] # retrospective target check only after calibration
  new_score=(base+torch.from_numpy(delta[source]))@W;r=lease.score(owner,W,rev,ep,b0,base);assert r is not None
  w=int(old_score.argmax());u=int(new_score.argmax());v1=int(r.scores.argmax());assert not r.allowed or u==v1
  wr.append(dict(wrapper=k,source=source,target=target,original_winner=w,candidate_winner=u,packed_winner=v1,old_first=w==target,new_first=u==target,packed_first=v1==target,allowed=r.allowed,exact=r.exact,score_sha=sha(r.scores.numpy()),execution_permitted=False))
 lease.close();payload=bank.payload_bytes;bank.close()
 result=dict(seed=3823,raw_sha256=proof["raw_sha256"],original_native_summary=proof["summary"],source_records=report,actual_fixed_wrapper_results=wr,payload=payload,execution_permitted=False)
 with a.out.open("x")as f:json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
 print("fresh detached first targets",*[sum(v[k]for v in wr)for k in ("old_first","new_first","packed_first")],"payload",payload,"allowed",sum(v["allowed"]for v in wr),"changed",[v for v in wr if v["original_winner"]!=v["candidate_winner"]])
if __name__=="__main__":main()
