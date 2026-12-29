"""Detached source-only context-axis audit on exact observed native receipts.
Geometry uses source identity/context/actual vectors only, never expected answers.
Expected lexical IDs enter AFTER fixed source-axis fitting, diagnostics only.
No native owner, inferred state, checkpoint, new readout, score or training mutation.
"""
import argparse,base64,gzip,hashlib,itertools,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
PIN_NATIVE="87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71"
PINS={
 "a2959":"fb01acc653930d916a643313b42828992caba7a1ad5225f26ab8bb791edccd7f",
 "y07":"dfc95d96ce0e77bc84bf416a4149c793662ee84ae8e64f38158c7796803e36dd",
 "2963-stock":"0030651cec1d67536677b58bf4cacc76feba5835bc7807d08df51f047f9f51b6",
 "2963-protect":"8078c6501bf729b1a2050471e04ce67b188687f9209579408e84967e6c264b4e",
 "2971-stock":"cfccc944beb8bc41aed86e1533adeaa2aa3d4ccd4ca357c133fb909da25d2aa4",
 "2971-protect":"e34a6d2f2d9f482c6c55eaefd9322f7798662193fefa76b5791ac78be77dd5dc",
}
CONTEXTS=("north archive","east archive")
EOS=50256
EPS=1e-10
def req(v,m):
 if not v:raise ValueError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def st(r,k):return [e for e in r if e["stage"]==k]
def vec(t,n):
 req(type(t)is dict and t["dtype"]=="float32"and t["shape"]==[n],"actual raw vector shape")
 b=base64.b64decode(t["b64"],validate=True);req(len(b)==n*4 and sha(b)==t["sha256"],"actual raw vector bytes")
 a=np.frombuffer(b,dtype="<f4").copy();req(np.isfinite(a).all(),"finite actual vector");return a
def typed(a):return data_sha256(torch.from_numpy(a))
def scores(r):
 b=base64.b64decode(r["score_f32_b64"],validate=True);req(len(b)==50257*4 and sha(b)==r["score_f32_sha256"],"actual full score bytes")
 a=np.frombuffer(b,dtype="<f4").copy();req(np.isfinite(a).all()and int(np.argmax(a))==r["winner"],"actual full vocabulary winner");return a
def unit(x):
 a=np.asarray(x,dtype=np.float64);n=float(np.linalg.norm(a))
 return a/n if n>EPS else None
def cosine(x,y):
 a,b=unit(x),unit(y);return None if a is None or b is None else float(np.clip(a@b,-1.,1.))
def source_meta(d):return dict(key=tuple(d["address"]),context=d["context"]["literal"],split=d["split"],role=d["cue"]["role"],wrapper=d["wrapper"])
def read_panel(x,d,c):
 # Actual source/physical receipt joins. No expected target in geometry object.
 ranks=x["ranks"];actual=x["actual"];out={"source":source_meta(d),"sid":x["key"],"mode":x["mode"],"tag":x["tag"],"steps":[],"ticks":actual["physical_ticks"],"actual":actual}
 req(x["key"]==d["source_id"]==c["key"]and d["prompt"]==c["prompt"]and sha(d["prompt"].encode())==d["raw_sha256"],"exact source declaration")
 req(c["response"] is not None and c["response"].encode() not in d["prompt"].encode() and len(c["response_ids"])==1 and not set(c["response_ids"])&set(c["prompt_ids"]),"absent answer scope")
 # Geometry consumes actual raw source query/preparation and observed physical read.
 src=st(x["events"],"raw_query");req(len(src)==1,"actual raw query")
 out["raw_query"]=vec(src[0]["vector"],64)
 observed=st(x["events"],"decoder_component")
 for r in ranks:
  if not r["eventful"]:
   out["steps"].append(dict(pos=r["position"],prefix=r["prefix"],eventful=False));continue
  matches=[]
  for e in observed:
   if e["pos"]!=r["position"]or e["prefix"]!=r["prefix"]:continue
   v=vec(e["read"],516)
   if typed(v)==r["feature_sha256"]:matches.append((e,v))
  req(len(matches)==1,"exact actual eventful read/feature digest join")
  e,v=matches[0];sc=scores(r)
  tr=[u for u in st(x["scoped"],"relation_token_transport")if u["pos"]==r["position"]and u["prefix"]==r["prefix"]]
  a=[u for u in st(x["scoped"],"relation_apical")if u["pos"]==r["position"]and u["prefix"]==r["prefix"]]
  req(len(tr)==len(a)==1 and not tr[0]["target_input"]and not tr[0]["source_authority"]and not a[0]["onset_target_injected"],"actual source-only transport and apical control")
  # Y07 transport stores hashes only; A2959/Y08 retain exact raw vector.
  te=tr[0];features={"read":v,"presented":vec(e["presented"],64),"decoder_q":vec(e["q"],64)}
  if te.get("context_residual") is not None:
   rv=vec(te["context_residual"],64);req(typed(rv)==te["context_sha"],"actual context residual join");features["context_residual"]=rv
  if te.get("native_mesh") is not None:
   nm=vec(te["native_mesh"],64);req(typed(nm)==te["native_mesh_sha"],"actual native Mesh before transport");features["native_mesh"]=nm
  if te.get("actual_transmitted") is not None:
   tv=vec(te["actual_transmitted"],64);req(typed(tv)==te["actual_transmitted_sha"]and np.array_equal(tv,features["presented"]),"actual transported native presentation")
  # Full-vocab score bytes and actual argmax joined independently from geometry.
  # Target labels are stored in separate evaluation fields, never used by fit.
  out["steps"].append(dict(pos=r["position"],prefix=r["prefix"],eventful=True,features=features,score=sc,winner=r["winner"],target=r["target"],apical=a[0]["trace_status"],row=a[0]["row"],feature_sha=r["feature_sha256"],score_sha=r["score_f32_sha256"]))
 out["expected"]=c["response_ids"][0]
 return out
def load(name,path):
 req(name in PINS,"predeclared receipt name")
 p=Path(path);h=hashlib.sha256();start=terminal=None;rows=[]
 f=gzip.open(p,"rb")if name=="y07"else p.open("rb")
 with f:
  for line in f:
   h.update(line);x=json.loads(line)
   if x["stage"]=="start":
    req(start is None,"single start");start=x;req(start["source"]==PIN_NATIVE,"native source pin")
    ds={d["source_id"]:d for d in start.get("source_declaration",start.get("declarations"))};cs={c["key"]:c for c in start["cases"]}
   elif x["stage"]=="terminal":terminal=x
   elif x["stage"]=="panel":
    good=(name=="a2959"and x["tag"].startswith("known/"))or(name=="y07"and x["tag"]=="learned")or(name not in ("a2959","y07")and x["tag"]=="post-A")
    if good:rows.append(read_panel(x,ds[x["key"]],cs[x["key"]]))
 req(h.hexdigest()==PINS[name]and terminal is not None,"complete exact archive/source SHA")
 mode_inv=Counter(r["mode"]for r in rows);expected={"a2959":{"off":8,"context":8,"sham":8,"fact":8},"y07":{"off":8,"context":8,"sham":8}}.get(name,{"context":16,"fact":16})
 req(dict(mode_inv)==expected and all(len(r["steps"])>=1 for r in rows),"fixed known panel inventory")
 return rows,dict(seed=start["seed"],mode_counts=dict(mode_inv),source=start["source"],raw_sha=h.hexdigest(),terminal=terminal["status"])
def pair_groups(rows,mode,split=None,role="giver"):
 # Source-only: no expected response fields read.
 g=defaultdict(dict)
 for r in rows:
  d=r["source"]
  if r["mode"]!=mode or d["role"]!=role or split is not None and d["split"]!=split:continue
  c=d["context"];req(c in CONTEXTS and c not in g[d["key"]],"unique paired source context")
  g[d["key"]][c]=r
 return {k:tuple(v[c]for c in CONTEXTS)for k,v in g.items()if set(v)==set(CONTEXTS)}
def geometry_only(rows):
 # Deliberately scrub lexical truths and native score vectors before any fit.
 return [dict(source=r["source"],sid=r["sid"],mode=r["mode"],tag=r["tag"],raw_query=r["raw_query"],
    steps=[dict(pos=s["pos"],eventful=s["eventful"],features=s.get("features"))for s in r["steps"]])for r in rows]
def getfeature(r,field):
 if field=="raw_query":return r[field]
 s=r["steps"][0];return s["features"].get(field)if s["eventful"]else None
def difference(pair,field):
 a,b=(getfeature(r,field)for r in pair)
 if a is None or b is None:return None
 a,b=unit(a),unit(b);return None if a is None or b is None else b-a
def fit_axis(pairs,field,signs=None):
 # Equal contribution per source group, unit pair differences. No target IDs.
 v=[];mid=[]
 for i,pair in enumerate(pairs):
  d=difference(pair,field);u=unit(d)if d is not None else None
  if u is None:continue
  a,b=(unit(getfeature(r,field))for r in pair)
  v.append(u*(signs[i]if signs else 1));mid.append((a+b)/2)
 if not v:return None
 w=unit(np.mean(v,axis=0))
 if w is None:return None
 return w,float(np.mean([m@w for m in mid]))
def evaluate_axis(fitted,pair,field):
 d=difference(pair,field)
 if fitted is None or d is None or unit(d)is None:return dict(available=False)
 w,b=fitted;u,v=(unit(getfeature(r,field))for r in pair)
 return dict(available=True,pair_cos=cosine(w,d),ordered=float(w@d)>EPS,
    individual_correct=int(float(u@w)<b-EPS)+int(float(v@w)>b+EPS),single_margin=[float(b-u@w),float(v@w-b)])
def geom(rows,kind):
 src=geometry_only(rows);fields=("raw_query","context_residual","native_mesh","presented","decoder_q","read")
 modes=sorted({r["mode"]for r in src});out={}
 for mode in modes:
  train=pair_groups(src,mode,"train")if kind in ("a2959","y07")else {}
  held=pair_groups(src,mode,"held_wrapper")if kind in ("a2959","y07")else pair_groups(src,mode,"held_wrapper")
  req(len(held)==(2 if kind in("a2959","y07") else 4),"fixed forward cue pairs")
  if not train:train=held
  res={}
  for field in fields:
   metrics=[]
   for k,pair in sorted(held.items()):
    others=[v for j,v in sorted(train.items())if j!=k]
    d=difference(pair,field)
    fit=fit_axis(others,field)
    # Matched source-label exchange: negate EVERY training context association;
    # exact same vectors/norm, opposing source-label axis, no answer or W.
    sham=fit_axis(others,field,[-1]*len(others))
    same=fit_axis([train[k]],field)if kind in("a2959","y07")else None
    # Strong source-only balanced pooled reference (includes same cue only on
    # earlier train wording; never fit same held evaluation group).
    pooled=fit_axis(list(train.values()),field)if kind in("a2959","y07")else None
    metrics.append(dict(cue=list(k),pair_delta_norm=float(np.linalg.norm(d))if d is not None else None,
      cross_cue=evaluate_axis(fit,pair,field),swapped_source=evaluate_axis(sham,pair,field),
      within_cue_earlier_wrapper=evaluate_axis(same,pair,field),pooled_earlier_wrapper=evaluate_axis(pooled,pair,field)))
   z=[m["cross_cue"]for m in metrics if m["cross_cue"]["available"]]
   delta=[m["pair_delta_norm"]for m in metrics if m["pair_delta_norm"]is not None]
   res[field]=dict(pairs=len(metrics),actual_delta_available=len(delta),nonzero=sum(d>EPS for d in delta),
      mean_delta_norm=float(np.mean(delta))if delta else None,available=len(z),positive_order=sum(x["ordered"]for x in z),
      identity_individual=sum(x["individual_correct"]for x in z),mean_pair_cos=float(np.mean([x["pair_cos"]for x in z]))if z else None,rows=metrics)
  out[mode]=res
 return out
def output_metrics(rows,kind):
 # Evaluation-only lexical truth. No fit/winner replacement.
 out={}
 for mode in sorted({r["mode"]for r in rows}):
  split="held_wrapper"if kind in("a2959","y07")else"held_wrapper"
  pairs=pair_groups(rows,mode,split);ledger=[];status=Counter()
  for k,(a,b)in sorted(pairs.items()):
   x,y=a["expected"],b["expected"];req(x!=y,"same cue distinct lexical truth")
   sa,sb=a["steps"][0],b["steps"][0]
   if not(sa["eventful"]and sb["eventful"]):ledger.append(dict(cue=list(k),available=False));continue
   v,w=(q["score"].astype(np.float64)for q in(sa,sb))
   l=[float(v[x]-v[y]),float(w[y]-w[x])]
   eos=[float(v[x]-v[EOS]),float(w[y]-w[EOS])]
   def kindof(r):
    s=r["steps"][0]
    if not s["eventful"]:return "unavailable"
    if s["winner"]==EOS:return "immediate_eos"
    if s["winner"]!=r["expected"]:return "wrong_content"
    if kind in("a2959","y07"):return "correct_onset_cap1"
    if len(r["steps"])<2 or not r["steps"][1]["eventful"]:return "right_onset_stop_unavailable"
    t=r["steps"][1];return "exact_name_eos"if t["winner"]==EOS and r["actual"]["learned_eos"]and r["actual"]["decision_ids"]==[r["expected"],EOS]else"right_onset_wrong_stop"
   astatus,bstatus=kindof(a),kindof(b);status.update([astatus,bstatus])
   ledger.append(dict(cue=list(k),available=True,context_lexical_margin=l,target_vs_eos=eos,
      correct_signed_context_shift=sum(l)>EPS,both_local_lexical_sign=l[0]>EPS and l[1]>EPS,
      both_actual_onset=sa["winner"]==x and sb["winner"]==y,
      both_exact=astatus==bstatus=="exact_name_eos",status=[astatus,bstatus],
      actual_onset_winners=[sa["winner"],sb["winner"]],ticks=[a["ticks"],b["ticks"]]))
  # All fixed held including reverse; do not infer missing counterpart.
  allstatus=Counter()
  for r in rows:
   if r["mode"]!=mode or r["source"]["split"] not in (("held_wrapper",)if kind in("a2959","y07")else("held_wrapper","held_inverse_combo")):continue
   s=r["steps"][0]
   if not s["eventful"]:z="unavailable"
   elif s["winner"]==EOS:z="immediate_eos"
   elif s["winner"]!=r["expected"]:z="wrong_content"
   elif kind in("a2959","y07"):z="correct_onset_cap1"
   elif len(r["steps"])<2 or not r["steps"][1]["eventful"]:z="right_onset_stop_unavailable"
   elif r["steps"][1]["winner"]==EOS and r["actual"]["learned_eos"]and r["actual"]["decision_ids"]==[r["expected"],EOS]:z="exact_name_eos"
   else:z="right_onset_wrong_stop"
   allstatus[z]+=1
  avail=[p for p in ledger if p["available"]]
  out[mode]=dict(pair_count=len(ledger),available=len(avail),correct_signed_context_shift=sum(p["correct_signed_context_shift"]for p in avail),
    both_local_lexical_sign=sum(p["both_local_lexical_sign"]for p in avail),both_actual_onset=sum(p["both_actual_onset"]for p in avail),
    both_exact=sum(p["both_exact"]for p in avail),forward_pair_status=dict(status),all_held_status=dict(allstatus),pairs=ledger)
 return out
def same_owner_context_fact(rows,kind):
 modes={r["mode"]for r in rows}
 if not {"context","fact"}<=modes:return None
 split="held_wrapper"if kind in("a2959","y07")else"held_wrapper"
 x=pair_groups(rows,"context",split);y=pair_groups(rows,"fact",split);req(set(x)==set(y),"same source owner context/fact pairs")
 out={}
 for k in sorted(x):
  rec={}
  for field in ("raw_query","context_residual","native_mesh","presented","decoder_q","read"):
   a=difference(x[k],field);b=difference(y[k],field)
   na=float(np.linalg.norm(a))if a is not None else None;nb=float(np.linalg.norm(b))if b is not None else None
   rec[field]=dict(context_delta=na,fact_delta=nb,ratio=nb/na if na is not None and nb is not None and na>EPS else None,axis_cos=cosine(a,b)if a is not None and b is not None else None)
  out[str(k)]=rec
 return out
def run(name,path):
 rows,meta=load(name,path)
 return dict(name=name,meta=meta,geometry=geom(rows,name),lexical_evaluation=output_metrics(rows,name),same_owner_context_fact=same_owner_context_fact(rows,name),
  limitations=["Source-axis fit uses only independent source context and actual read vectors. A2959/Y07 fit earlier trained wrapper and test source-disjoint cue; A72 post-A evaluation-only cross-cue leave-one-out on held input geometry, not independent trained language model.",
   "Source-label swapped axis is deterministic negative; no native intervention or output training. Target lexical IDs enter only evaluation.",
   "Pair orientation uses paired observations; not a single-query inference claim. Individual source-context classifier is secondary. Actual eventless vectors never imputed. No W reconstruction or causal attribution."])
if __name__=="__main__":
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 a=argparse.ArgumentParser();a.add_argument("name",choices=PINS);a.add_argument("path",type=Path);z=a.parse_args()
 print(json.dumps(run(z.name,z.path),sort_keys=True,separators=(",",":"),allow_nan=False))
