"""Cross-arm exact held overlap and negative output qualification on Y47."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
def check(path,audit_dir):
 H=hashlib.sha256();P={};F={};term=None
 for l in path.open("rb"):
  H.update(l);r=json.loads(l)
  if r["stage"]=="panel" and r["tag"]in ("B","negative","revoked"):
   key=(r["tag"],r["key"]);assert key not in P
   a=r["actual"];ids=[];eventful=[]
   for rank,rec in zip(r["ranks"],r["receipts"]):
    raw=base64.b64decode(rank["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==rank["score_f32_sha256"] and len(raw)==50257*4
    s=np.frombuffer(raw,np.float32);assert rank["eventful"]==rec["eventful"]
    eventful.append(rank["eventful"])
    if rank["eventful"]:assert int(s.argmax())==rank["winner"]==rec["argmax"];ids.append(int(s.argmax()))
   assert ids==a["decision_ids"]
   auth=any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"])
   P[key]=dict(exact=r["exact"],decision_ids=ids,learned_eos=a["learned_eos"],eventless=a["eventless_decisions"],content=a["observed_output"],authority=auth,score_checks=len(eventful),blank_eos=ids==[50256]and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()=="")
  elif r["stage"]=="population_gain" and not r["training"]:
   F.setdefault(r["source"],[]).append((r["authorized"],r["gain"],r["before"]["sha256"],r["after"]["sha256"]))
  elif r["stage"]=="terminal":term=r
 audit=json.loads((audit_dir/(path.stem+".audit.json")).read_text());assert H.hexdigest()==audit["raw_sha256"] and term["status"]=="COMPLETE"
 negative={}
 for (tag,key),x in P.items():
  if tag not in ("negative","revoked"):continue
  # The same literal held key occurred before revoke; only final source
  # entries after revocation may be blocked. Filter by raw chronological
  # query scope in the separate streaming verification below.
  assert not x["authority"];negative[f"{tag}/{key}"]=x
 assert len(negative)==6
 # Verify actual all calls within unsupported/revoked panel context
 # by source + terminal revocation chronology, not earlier supported same key.
 revoked=False;checks=0
 for l in path.open("rb"):
  r=json.loads(l)
  if r["stage"]=="revocation":revoked=True;revkey=r["source"]
  elif r["stage"]=="population_gain" and not r["training"] and (str(r["source"]).startswith("neg-") or revoked and r["source"]==revkey):
   assert not r["authorized"] and r["gain"]==1. and r["before"]["sha256"]==r["after"]["sha256"];checks+=1
 return dict(arm=term["arm"],seed=term["seed"],raw_sha256=H.hexdigest(),correct=sorted(k for (tag,k),v in P.items()if tag=="B"and v["exact"]),negative=negative,negative_blocked_exact_calls=checks,negative_full_vocab_checks=sum(x["score_checks"]for x in negative.values()),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--audit-dir",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();R=[check(x,a.audit_dir)for x in a.raw]
 stock=next(set(x["correct"])for x in R if x["arm"]=="stock")
 for x in R:
  z=set(x["correct"]);x.update(stock_correct_retained=len(stock&z),stock_correct_lost=sorted(stock-z),new_correct=len(z-stock),negative_blank_eos=sum(v["blank_eos"]for v in x["negative"].values()))
 with a.out.open("x")as f:json.dump(R,f,indent=2,sort_keys=True);f.write("\n")
 for x in R:print(x["arm"],x["stock_correct_retained"],x["new_correct"],x["negative_blank_eos"],x["negative_blocked_exact_calls"],x["negative_full_vocab_checks"])
if __name__=="__main__":main()
