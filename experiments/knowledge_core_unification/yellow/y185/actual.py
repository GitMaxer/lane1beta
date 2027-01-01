"""Actual native archived source-to-wrapper proof and non-reproducing evaluation."""
import argparse,base64,hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/"y171"),str(ROOT/"y176")]
spec=importlib.util.spec_from_file_location("y171_actual",ROOT/"y171"/"actual.py");mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
from selected_archive import selected
from diagnose_split import dec,sha
from experiments.knowledge_core_unification.yellow.y176.qualified_read.codec import upper_norm
from transfer import certify
def run(seed):
 W,Q,payload=mod.load(seed,include_original=True);wn=np.empty(W.shape[1],np.float64)
 for lo in range(0,W.shape[1],4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 b=ROOT/"y143"/"evidence"/f"{seed}-stock";man=Path(str(b)+".native.parts.json");rec=Path(str(b)+".archive.json")
 proof=json.loads(Path(str(b)+".inverse.json").read_text());assert proof["status"]=="INDEPENDENT_Y143_NATIVE_INVERSE_PASS"
 C={};R={};A={};P={}
 def want(d):return d["stage"]=="inverse_calibration"or(d["stage"]=="paired_source_probe"and d["phase"]=="post")or d["stage"]=="inverse_actual_read"or(d["stage"]=="panel"and d["tag"]in("rehearsal","source_calibrated","wrong_source","opposite"))
 for d in selected(man,rec,want):
  st=d["stage"]
  if st=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  elif st=="paired_source_probe":assert d["authority"] and d["source"]not in R;R[d["source"]]=d
  elif st=="inverse_actual_read":A.setdefault((d["mode"],d["source"]),[]).append(d)
  elif st=="panel":P[d["tag"],d["key"]]=d
 assert len(C)==len(R)==36 and len(P)==144
 out=[]
 for (mode,k),p in P.items():
  if mode=="rehearsal":continue
  rank=p["ranks"][0];matches=[d for d in A[mode,k]if mod.data_sha256(torch.from_numpy(dec(d["actual"])))==rank["feature_sha256"]];assert matches
  a=matches[0];source=a["calibration_source"];r=C[source];post=R[source];assert a["row"]==r["row"]==post["row"]and a["current_fact"] and a["eventful"]
  z=(dec(post["positions"]["0"]["feature"])+dec(r["delta"])).astype(np.float32);target=int(r["target"]);s=(torch.from_numpy(z)@W).numpy();wr=dec(a["actual"]);wscore=(torch.from_numpy(wr)@W).numpy();assert sha(wscore)==rank["score_f32_sha256"]and int(wscore.argmax())==rank["winner"]
  cert=certify(W.numpy(),wn,z,wr,s,target)
  if cert["source_correct"]:
   bound=cert.pop("bound");x=s.astype(np.float64);y=wscore.astype(np.float64);error=np.abs((x[target]-x)-(y[target]-y));assert np.all(error<=bound+1e-7)
  assert not cert["tight_cert"]or rank["winner"]==target
  stock=P["rehearsal",k];out.append(dict(mode=mode,key=k,source=source,source_target=target,wrapper_winner=rank["winner"],acquired_source_winner_preserved=rank["winner"]==target,native_exact=bool(p["exact"]),stock_exact=bool(stock["exact"]),gain=bool(p["exact"]and not stock["exact"]),loss=bool(stock["exact"]and not p["exact"]),**cert))
 return dict(seed=seed,raw_sha256=proof["raw_sha256"],records=out,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);R=[run(s)for s in(3803,3809)]
 with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
 for r in R:
  for m in("source_calibrated","wrong_source","opposite"):
   rows=[v for v in r["records"]if v["mode"]==m];print(r["seed"],m,{k:sum(v[k]for v in rows)for k in("source_correct","global_cert","individual_cert","tight_cert","gain","loss")},sum(v["gain"]and v["tight_cert"]for v in rows))
if __name__=="__main__":main()
