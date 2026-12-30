"""Independent actual source sparse matrix, bounded transport and native read receipt audit."""
import argparse,base64,hashlib,json,sys,importlib.util
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[2]/"confidence_preserving_apical"/"transport.py"
if hashlib.sha256(P.read_bytes()).hexdigest()!="403df7c62b6e23780226f81fd88b3935051bba69d058e28ce4f1e0bf8997611c":raise RuntimeError("exact qualified Wave8 confidence transport")
S=importlib.util.spec_from_file_location("yellow_y133_independent_transport",P);M=importlib.util.module_from_spec(S);sys.modules[S.name]=M;S.loader.exec_module(M)
transport=M.transport
MODES=("post","fallback_all","source_only","bounded_source","bounded_sham","bounded_opposite","full_swr_ablation","stock_repeat")
BOUNDED=set(MODES[3:6]);FIELDS=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
def req(v,m):
 if not v:raise ValueError(m)
def arr(r):
 b=base64.b64decode(r["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==r["sha256"],"actual array digest")
 a=np.frombuffer(b,dtype=np.dtype(r["dtype"])).reshape(r["shape"]).copy();req(np.isfinite(a).all(),"finite evidence");return torch.from_numpy(a)
def chunks(x,cols):
 return torch.cat([arr(c)for c in x],dim=0)if x else torch.empty((0,cols),dtype=torch.float32)
def sh(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def audit_gate(d,base,vocab,source_deltas):
 if not d["learned_context_allowed"]:
  req(d["score"]is None and d["code"]is None and not d["actual_result_nonempty"]and d["intersection"]is None,"exact learned score withheld");return
 row=d["row"];req(d["eligible"]and row in source_deltas and d["actual_result_nonempty"]and not d["target_input"],"source-qualified read score")
 rr,delta=source_deltas[row];c=d["code"];ix=arr(c["rows"]);v=arr(c["drives"]);code=torch.zeros(c["shape"],dtype=torch.float32);code[ix]=v
 req(data_sha256(code)==c["code_sha"],"actual code vector identity")
 W=base.double();W[rr]+=delta;W=W.to(base)
 actual=float(d["gain"])*(v@W[:, :len(vocab)].index_select(0,ix))
 req(torch.equal(actual,arr(d["score"])) and d["intersection"]==len(set(ix.tolist())&set(rr.tolist())),"independent full matrix actual sparse score and row overlap")
def audit_transport(d,g):
 req(d["mode"]==g["mode"]and d["source"]==g["source"]and d["row"]==g["row"]and d["tick"]==g["tick"]and torch.equal(arr(d["actual_score"]),arr(g["score"])) and not d["target_input"],"one actual source score context")
 u=arr(d["unit_cue"]);cue=arr(d["source_cue"]);v=arr(d["native_replay_context"]);out=arr(d["actual_output"]);score=arr(d["actual_score"])
 req(torch.equal(u,torch.nn.functional.normalize(cue.to(v),p=2,dim=0)),"exact source cue normalization")
 if float(v.norm())==0.:
  req(d["status"]=="native_flat_fallback"and torch.equal(out,v)and d["confidence"]==d["nominal_angle"]==d["actual_angle"]==0.,"native actual flat context fallback")
 else:
  r=transport(u.numpy(),v.numpy(),score.numpy(),mode={"bounded_source":"source_residual","bounded_sham":"sham","bounded_opposite":"opposite"}[d["mode"]])
  req(np.array_equal(out.numpy(),r.vector)and d["status"]==r.status and abs(d["confidence"]-r.confidence)<1e-12 and abs(d["nominal_angle"]-r.nominal_angle)<1e-12 and abs(d["actual_angle"]-r.actual_angle)<1e-12 and d["actual_angle"]<=.350001,"exact source-bounded matched-angle transport")
def run(path):
 H=hashlib.sha256();base=None;W=None;vocab=None;source_deltas={};callbacks={};anchor=None;pending=[];transported=[];P={};summary=None;t=None;cases={};score_count=0;transport_count=0
 for l in path.open("rb"):
  H.update(l);d=json.loads(l);st=d["stage"]
  if st=="start":cases={r["key"]:r for r in d["cases"]}
  elif st=="sparse_source_base":
   req(base is None,"single actual apical base");base=torch.zeros(d["shape"],dtype=torch.float32);ix=torch.tensor(d["rows"],dtype=torch.int64);base[ix]=chunks(d["values"],base.shape[1]);req(data_sha256(base)==d["weight_sha"],"exact whole actual apical base");W=base.clone();vocab=d["vocab"]
  elif st=="sparse_source_delta":
   k=d["row"];ix=torch.tensor(d["rows"],dtype=torch.int64);bv=chunks(d["before"],W.shape[1]);av=chunks(d["after"],W.shape[1]);req(k not in source_deltas and torch.equal(W[ix],bv)and data_sha256(W)==d["w_before"],"exact before source sparse delta")
   W[ix]=av;req(data_sha256(W)==d["w_after"],"exact after source sparse delta");source_deltas[k]=(ix,av.double()-bv.double())
  elif st=="actual_swr_callback":
   req(d["row"]in source_deltas and d["row"]not in callbacks and d["apical_updates"]==2 and d["source_eligible"]and d["apical_write_permitted"],"actual source qualified callback");callbacks[d["row"]]=d
  elif st=="sparse_read_anchor":
   req(anchor is None and len(callbacks)==len(source_deltas)==4 and data_sha256(W)==d["weight_sha"]and {int(k):v for k,v in d["replayed"].items()}=={k:r["source"]for k,r in callbacks.items()}and {int(k):v for k,v in d["source_rows"].items()}=={k:r[0].tolist()for k,r in source_deltas.items()},"exact current four-source apical bank")
   req(d["source_delta_bytes"]==sum(x.numel()*x.element_size()+v.numel()*v.element_size()for x,v in source_deltas.values())and d["hypothetical_dense_source_bytes"]==len(source_deltas)*base.numel()*8,"exact sparse attribution memory")
   anchor=d
  elif st=="sparse_read_gate":
   req(anchor and d["tick"]>=anchor["clock"]and d["mode"]in ("fallback_all","source_only",*BOUNDED),"actual restored read gate");audit_gate(d,base,vocab,source_deltas);score_count+=int(d["learned_context_allowed"]);pending.append(d)
  elif st=="sparse_bounded_transport":
   req(pending and pending[-1]["learned_context_allowed"]and pending[-1]["mode"]in BOUNDED,"actual bounded gate preceding context");audit_transport(d,pending[-1]);transport_count+=1;transported.append(d)
  elif st=="panel"and d["tag"]in MODES:
   mode=d["tag"];key=d["key"];req((mode,key)not in P,"unique actual panel")
   if mode in ("fallback_all","source_only",*BOUNDED):
    req(all(r["mode"]==mode and r["source"]==key for r in pending),"same actual read-only panel scope")
    # The original native token scope records every available apical cue;
    # all gates must match unique current row and actual scoped trace.
    cues=[x for x in d["scoped"]if x["stage"]=="relation_apical_cue"and x["cue_sha"]is not None]
    contexts=[x for x in d["scoped"]if x["stage"]=="relation_apical"and x["trace_status"]=="unique"]
    req(len(cues)==len(pending)and len(contexts)==len(pending),"one gate per actual available native apical cue")
    for g,c in zip(pending,contexts):
     req(g["row"]==c["row"]and g["source"]==c["source"]and g["eligible"]==(c["row"]in callbacks)and g["learned_context_allowed"]==(g["eligible"]and mode!="fallback_all"),"exact current source/fact native row receipt")
    req(len(transported)==(sum(r["learned_context_allowed"]for r in pending)if mode in BOUNDED else 0),"every actual bounded context consumed once")
   else:req(not pending and not transported,"no extra read gate in stock/ablation")
   pending=[];transported=[]
   if mode!="post":req(anchor and d["owner_after"]==anchor["owner"],"exact restored native owner")
   wanted=d["expected"];a=d["actual"];exact=bool(a["decision_ids"]==wanted and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[key]["response"])
   req(exact==d["exact"],"actual native complete speech result")
   replayed=any(e["stage"]=="relation_selected"and e["authority"]and e["row"]in callbacks for e in d["scoped"])
   P[mode,key]=dict(exact=exact,replayed=replayed,eventful=bool(d["ranks"]and d["ranks"][0]["eventful"]),physical_ticks=a["physical_ticks"],fields={f:sh(d[f])for f in FIELDS})
  elif st=="sparse_read_result":summary=d
  elif st=="terminal":t=d
 req(t and t["status"]=="COMPLETE"and anchor and summary and summary["stock_repeat_exact"]and summary["owner"]==anchor["owner"]and summary["clock"]==anchor["clock"]and not pending and not transported,"complete actual read-only mode receipt")
 keys=sorted(k for mode,k in P if mode=="post");req(len(keys)==18 and set(P)=={(m,k)for m in MODES for k in keys},"complete actual mode/held panel inventory")
 stats={}
 for m in MODES:
  r=[P[m,k]for k in keys];stats[m]=dict(exact=sum(v["exact"]for v in r),replayed_exact=sum(v["exact"]and v["replayed"]for v in r),eventful=sum(v["eventful"]for v in r),eval_ticks=sum(v["physical_ticks"]for v in r))
  req(stats[m]==summary["modes"][m],"independent actual read mode counts")
 req(all(P["post",k]["fields"]==P["stock_repeat",k]["fields"]for k in keys),"exact repeated actual stock panel")
 for m in ("source_only",*BOUNDED):
  req(all(P[m,k]["fields"]==P["fallback_all",k]["fields"]for k in keys if not P["fallback_all",k]["replayed"]),"nonreplayed source exact fallback parity")
 return dict(status="INDEPENDENT_Y133_SPARSE_BOUNDED_NATIVE_READ_PASS",seed=t["seed"],raw_sha256=H.hexdigest(),actual_source_score_count=score_count,bounded_actual_contexts=transport_count,source_delta_bytes=anchor["source_delta_bytes"],hypothetical_dense_source_bytes=anchor["hypothetical_dense_source_bytes"],modes=stats,stock_repeat_exact=True,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,indent=2,sort_keys=True);f.write("\n")
 print(r)
if __name__=="__main__":main()
