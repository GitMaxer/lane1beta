"""Audit matched arms; not an optimizer or target-dependent inference."""
import argparse,json,math,hashlib,gzip
from pathlib import Path
from trajectory import MODES,require
def digest(a):return hashlib.sha256(json.dumps(a,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def first(z):return bool(z["ranks"]) and z["ranks"][0]["eventful"]
def sig(z):
 return [z["key"],z["owner"],z["exact"],z["actual"]["decision_ids"],z["clock"],[(r["eventful"],r["feature_sha256"],r["score_f32_sha256"])for r in z["ranks"]]]
def pairs(panel):
 by={x["key"]:x for x in panel}
 return sum(bool(x["exact"] and by["held-1-"+k.removeprefix("held-0-")]["exact"])for k,x in by.items()if k.startswith("held-0-"))
def audit(d):
 require(d["variant"]=="train_only_source_trajectory" and d["mode"]in MODES and len(d["waves"])==6 and len(d["trajectory"])==3,"complete native experiment")
 for i,w in enumerate(d["waves"],1):
  a=w["actual"];require(w["wave"]==i and a["physical_ticks"]==24*(10 if i<=3 else 12) and a["expected_positions"]==48 and a["scored"]+a["eventless"]==48 and a["scored"]==len(w["credit"]),"exact matched physical/native budget")
  if i>3:require(len(w["trajectory"])==24 and all(x["ticks"]==4 for x in w["trajectory"]),"actual trajectory receipts")
 p=d["panels"];a=p["A3"];b=p["A6"];n=p["negative"];initial=p["initial"]
 require(len(a)==len(b)==len(initial)==16 and len(n)==6 and [x["key"]for x in a]==[x["key"]for x in b]==[x["key"]for x in initial],"fixed held inventory")
 require(all(z["ranks"] and all(r["full_vocabulary_count"]==50257 for r in z["ranks"]) for z in a+b+n+initial),"native full-vocabulary inventory")
 require(all(not z["exact"] or z["actual"]["learned_eos"] and z["actual"]["eventless_decisions"]==0 for z in a+b),"strict content plus actual EOS")
 retained=sum(x["exact"] is True and y["exact"] is True for x,y in zip(a,b))
 orig_acquired=sum(x["exact"] is False and y["exact"] is True for x,y in zip(initial,a))
 n0=sum(bool(x["actual"]["observed_output"].strip())for x in n)
 return dict(mode=d["mode"],seed=d["seed"],pristine=d["pristine"],A3_owner=a[0]["owner"],A3_observed_receipts_sha256=digest([{k:z[k]for k in ("key","actual","ranks","scoped","clock")}for z in a]),common_credit_sha256=[digest(w["credit"])for w in d["waves"][:3]],A3_exact=sum(x["exact"] is True for x in a),A3_genuine_acquired=orig_acquired,A6_exact=sum(x["exact"] is True for x in b),A6_retained=retained,A6_new_held=sum(x["exact"] is False and y["exact"] is True for x,y in zip(a,b)),A6_pairs=pairs(b),A3_to_A6_case_flags=[dict(key=x["key"],A3_exact=x["exact"],A6_exact=y["exact"],A6_first_eventful=first(y),A6_native_eos=y["actual"]["learned_eos"])for x,y in zip(a,b)],A6_first_eventful=sum(first(x)for x in b),A6_learned_eos=sum(x["actual"]["learned_eos"]for x in b),negative_nonempty=n0,negative_outputs=[x["actual"]["observed_output"] for x in n],negative_authorized_trace=sum(any(t.get("stage")=="relation_apical" and t.get("trace_status")=="unique" for t in x["scoped"]) for x in n),eval_ticks=sum(z["clock"] for panel in p.values() for z in panel),free_calls=sum(len(panel) for panel in p.values()),negative_first_eventful=sum(first(x)for x in n),negative_eos=sum(x["actual"]["learned_eos"]for x in n),train_ticks=sum(w["actual"]["physical_ticks"]for w in d["waves"]),wave_scored=[dict(onset=sum(x["pos"]==0 for x in w["credit"]),stop=sum(x["pos"]==1 for x in w["credit"]),onset_actual_W_path=math.fsum(x["applied"]for x in w["credit"]if x["pos"]==0),stop_actual_W_path=math.fsum(x["applied"]for x in w["credit"]if x["pos"]==1))for w in d["waves"]],authorized=[sum(x["authorized"]for x in w)for w in d["trajectory"]])
def comparison(records):
 require(set(records)==set(MODES),"all three arms, do not impute missing")
 base=records["repeat"];rows=[audit(records[m])for m in MODES]
 require(all(x["seed"]==rows[0]["seed"] and x["pristine"]==rows[0]["pristine"] for x in rows),"same pristine checkpoint witness")
 owner_matched=all(x["A3_owner"]==rows[0]["A3_owner"] for x in rows)
 baseline_receipts_matched=True
 for m,d in records.items():
  baseline_receipts_matched &= all(x["ranks"]==y["ranks"] and x["actual"]==y["actual"] and x["scoped"]==y["scoped"] and x["key"]==y["key"] for x,y in zip(d["panels"]["A3"],base["panels"]["A3"]))
  require(all(w["actual"]["lessons"]==v["actual"]["lessons"]for w,v in zip(d["waves"],base["waves"])),"same lesson schedules")
 # Partial acquisition is not strict A admission. Never promote on a single seed.
 strict=rows[0]["A3_exact"]==16 and rows[0]["A3_genuine_acquired"]==16
 for d in records.values():
  require([w["credit"]for w in d["waves"][:3]]==[w["credit"]for w in base["waves"][:3]],"common native writer receipts differ")
 return dict(arms=rows,strict_A3_content_qualified=strict,exact_A3_owner_matched=owner_matched,exact_A3_observed_receipts_matched=baseline_receipts_matched,strict_causal_qualified=bool(strict and owner_matched and baseline_receipts_matched),release=False,reason="no promotion: partial acquired baseline; exact owner witness must match; unsupported output and phase dose differ; single seed and no qualified independent replication")
def main():
 p=argparse.ArgumentParser();p.add_argument('paths',nargs=3,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--strict',action='store_true');a=p.parse_args()
 records={};raw_hashes={}
 for path in a.paths:
  raw=gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes();r=json.loads(raw);require(r["mode"]not in records,"duplicate arm");records[r["mode"]]=r;raw_hashes[r["mode"]]=hashlib.sha256(raw).hexdigest()
 report=comparison(records);report["raw_summary_sha256"]=raw_hashes;a.out.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
 if a.strict:require(report["strict_causal_qualified"],"strict acquired owner/content gate failed (diagnostic preserved)")
if __name__=="__main__":main()
