"""Actual native archived W/read factorial, source set vs physical order."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"y160"))
from factorial import load,score,margin,cosine
NAMES={"historical_greedy":("y108","3809-stock"),"historical_sorted":("y151","3809-historical_sorted"),"optimal_slots":("y151","3809-optimal_replaced"),"optimal_sorted":("y140","3809-global_q6")}
PAIRS=(("historical_greedy","historical_sorted","order_historical"),("optimal_slots","optimal_sorted","order_optimal"),("historical_greedy","optimal_slots","subset_slots"),("historical_sorted","optimal_sorted","subset_sorted"))
def run():
 D={}
 for name,(folder,stem)in NAMES.items():
  b=ROOT/folder/"evidence"/stem
  if folder=="y151":
   r=json.loads(Path(str(b)+".receipts.json").read_text());o=json.loads(Path(str(b)+".observable.json").read_text());p=json.loads(Path(str(b)+".baseline.json").read_text());assert r["status"]=="INDEPENDENT_Y151_GLOBAL_ORDER_REHEARSAL_AUDIT_PASS"and o["status"]=="INDEPENDENT_Y151_OBSERVABLE_PAIRED_BASELINE_PASS"and p["status"]=="EXACT_Y151_OBSERVED_BASELINE_PARITY_WITH_EXPLICIT_OWNER_DIGEST_CHECK"and r["raw_sha256"]==p["raw_sha256"]==o["raw_sha256"]
  D[name]=load(Path(str(b)+".native.parts.json"),Path(str(b)+".archive.json"),Path(str(b)+".chain.json"))
 S=D["historical_greedy"]
 assert all(r["W0_sha"]==S["W0_sha"]and r["source_keys"]==S["source_keys"]and r["held_keys"]==S["held_keys"]and np.array_equal(r["source_target"],S["source_target"])and np.array_equal(r["held_target"],S["held_target"])and np.array_equal(r["Q"],S["Q"])and np.array_equal(r["Hb"],S["Hb"])for r in D.values())
 G={};grid={}
 for w,wr in D.items():
  grid[w]={}
  for q,qr in D.items():
   Hs=score(wr["W"],qr["Hf"]);Ms=margin(Hs,S["held_target"]);C=Hs.argmax(1)==S["held_target"]
   Ss=score(wr["W"],qr["R"]);src=margin(Ss,S["source_target"]);sc=Ss.argmax(1)==S["source_target"]
   G[w,q]=(Ms,C)
   grid[w][q]=dict(first_correct=int(C.sum()),mean_margin=float(Ms.mean()),source_correct=int(sc.sum()),source_mean_margin=float(src.mean()))
 for k in D:assert grid[k][k]["first_correct"]==D[k]["actual_first"]
 effects={}
 for i,j,key in PAIRS:
  aa,ab,ba,bb=(G[a,b]for a,b in((i,i),(i,j),(j,i),(j,j)));rows=[]
  for n,s in enumerate(S["held_keys"]):
   a,b,c,d=(v[0][n]for v in(aa,ab,ba,bb));ca,cb,cc,cd=(bool(v[1][n])for v in(aa,ab,ba,bb));wc=.5*(c-a+d-b);rc=.5*(b-a+d-c)
   assert abs(wc+rc-(d-a))<1e-10
   gain=cd and not ca;loss=ca and not cd
   kind=("both"if cb and cc else"read_only"if cb else"W_only"if cc else"interaction")if gain else("both"if not cb and not cc else"read_only"if not cb else"W_only"if not cc else"interaction")if loss else"unchanged"
   rows.append(dict(key=s,W_effect=float(wc),read_effect=float(rc),gain=gain,loss=loss,kind=kind,margin_before=float(a),margin_after=float(d)))
  teacher=[]
  for k in sorted(set(D[i]["teacher"])&set(D[j]["teacher"])):
   a=D[i]["teacher"][k];b=D[j]["teacher"][k];assert a["target"]==b["target"]
   teacher.append(dict(source=k[0],position=k[1],teacher_x_cos=cosine(a["x"],b["x"]),direction_cos=cosine(a["z"],b["z"]),error_cos=cosine(a["e"],b["e"])))
  effects[key]=dict(baseline=i,candidate=j,gains=sum(r["gain"]for r in rows),losses=sum(r["loss"]for r in rows),type_counts={g:{k:sum(r[g]and r["kind"]==k for r in rows)for k in("W_only","read_only","both","interaction")}for g in("gain","loss")},W_mean=float(np.mean([r["W_effect"]for r in rows])),read_mean=float(np.mean([r["read_effect"]for r in rows])),held_cos=float(np.mean([cosine(a,b)for a,b in zip(D[i]["Hf"],D[j]["Hf"])])),source_cos=float(np.mean([cosine(a,b)for a,b in zip(D[i]["R"],D[j]["R"])])),teacher_cos=float(np.mean([r["teacher_x_cos"]for r in teacher])),shared_teacher_positions=len(teacher),teacher=teacher,held=rows)
 actual={k:{i:r[i]for i in("actual_first","actual_exact","actual_EOS","native_chain_updates","actual_score_max_error","teacher_native_score_error")}for k,r in D.items()}
 a,b,c,d=(actual[k]["actual_exact"]for k in NAMES)
 return dict(status="EXACT_Y168_ACTUAL_SOURCE_ORDER_WEIGHT_READ_FACTORIAL",seed=3809,raw_hashes={k:r["raw_sha256"]for k,r in D.items()},W0_sha=S["W0_sha"],W1_sha={k:r["W1_sha"]for k,r in D.items()},grid=grid,actual=actual,effects=effects,actual_count_interaction=d-c-b+a,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run()
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["actual"],r["actual_count_interaction"]);print({k:{m:v[m]for m in("gains","losses","type_counts","W_mean","read_mean","held_cos","teacher_cos")}for k,v in r["effects"].items()})
if __name__=="__main__":main()
