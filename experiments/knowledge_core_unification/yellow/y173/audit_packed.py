"""Independent packed-only native read, source proof and full rival audit."""
import argparse,base64,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"y146"))
from quantize import encode,upper_norm
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dec(r):
 x=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(x).hexdigest()==r["sha256"]
 return np.frombuffer(x,np.float32).reshape(r["shape"]).copy()
def score(W,Q):
 a=np.empty((len(Q),50257),np.float64)
 for lo in range(0,50257,4096):a[:,lo:lo+4096]=Q@W.numpy()[:,lo:lo+4096].astype(np.float64)
 return a
def margin(S,y):
 a=S.copy();v=a[np.arange(len(y)),y].copy();a[np.arange(len(y)),y]=-np.inf
 return v-a.max(1)
def dig(x):return data_sha256(torch.from_numpy(x))
def selected(p):
 q=[r["row"]for r in p["scoped"]if r["stage"]=="relation_selected"and r["authority"]]
 assert len(q)<=1
 return q[0]if q else None
def check_cert(W,wn,base,decoded,error):
 z=(base+decoded).astype(np.float32);s=(torch.from_numpy(z)@W).numpy().astype(np.float64)
 w=int(s.argmax());m=float(s[w]);s[w]=-np.inf;m-=float(s.max())
 eps=np.finfo(np.float32).eps;gamma=len(base)*eps/(1.-len(base)*eps)
 radius=float((error+eps*(2*upper_norm(base.astype(np.float64))+2*upper_norm(decoded.astype(np.float64))+error))*(1.+2048*np.finfo(np.float64).eps))
 bound=float((radius+gamma*(2*upper_norm(z.astype(np.float64))+radius))*(wn[w]+wn.max())+1e-8)
 return z,dict(certified=m>bound,margin=m,bound=bound,quantized_winner=w)
def check_tight(W,wn,b,d,err):
 z=(b+d).astype(np.float32);s=(torch.from_numpy(z)@W).numpy().astype(np.float64);w=int(s.argmax());g=s[w]-s;g[w]=np.inf
 eps=np.finfo(np.float32).eps;gamma=len(b)*eps/(1.-len(b)*eps)
 radius=float((err+eps*(2*upper_norm(b.astype(np.float64))+2*upper_norm(d.astype(np.float64))+err))*(1.+2048*np.finfo(np.float64).eps))
 dot=gamma*(2*upper_norm(z.astype(np.float64))+radius);sum_norm=wn[w]+wn
 worst=float((radius+dot)*(wn[w]+wn.max())+1e-8);individual=(radius+dot)*sum_norm+1e-8
 weak=np.flatnonzero(g<=individual);B=individual.copy()
 if len(weak)<=128:
  for j in weak:
   difference=W[:,w].numpy().astype(np.float64)-W[:,j].numpy().astype(np.float64)
   norm=upper_norm(difference)+4*np.finfo(np.float64).eps*sum_norm[j]
   B[j]=min(B[j],radius*norm+dot*sum_norm[j]+1e-8)
 return z,dict(winner=w,global_cert=bool(g.min()>worst),individual_cert=not len(weak),tight_cert=bool(np.all(g>B)),global_margin=float(g.min()),global_bound=worst,individual_min_slack=float(np.min(g-individual)),tight_min_slack=float(np.min(g-B)),refined_rivals=len(weak)if len(weak)<=128 else 0,remaining_rivals=int((g<=B).sum()))
def same_tight(a,b):
 assert set(a)==set(b)
 for k,v in a.items():
  if type(v)is float:assert abs(v-b[k])<1e-9
  else:assert v==b[k]
def same_cert(a,b):
 assert a["certified"]==b["certified"]and a["quantized_winner"]==b["quantized_winner"]and abs(a["margin"]-b["margin"])<1e-9 and abs(a["bound"]-b["bound"])<1e-9
def run(path):
 H=hashlib.sha256();W=torch.empty((516,50257),dtype=torch.float32);end=0;anchor=None;pending=None;latest=None;n=0;last=None;t=None;P={};R={};C={};A=[];Kc={};result=None;release=None
 modes=("source_calibrated","packed","stock_repeat","future_stock","future_packed")
 for line in path.open("rb"):
  H.update(line);d=json.loads(line);st=d["stage"]
  if st=="relation_token_result":latest=d
  elif st=="full_projector_chunk":
   assert d["left"]==end and d["right"]==min(end+4096,50257);W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
  elif st=="projector_chain_anchor":
   assert anchor is None and end==50257 and d["weight_sha"]==sha(W.numpy())and d["logical_sha"]==data_sha256(W);anchor=d
  elif st=="paired_source_probe":
   k=(d["phase"],d["source"]);assert k not in R and d["authority"]and d["positions"]["0"]["status"]=="ACTUAL_EVENTFUL_SOURCE_POSITION"
   v=d["positions"]["0"];x=dec(v["feature"]);assert x.shape==(516,)and v["feature_digest"]==dig(x)and d["projector_sha"]==data_sha256(W)
   R[k]=(d,x.astype(np.float64))
  elif st=="margin_guard"and anchor is not None:
   sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP")
   assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"]and pending is None
   raw=base64.b64decode(latest["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"]
   e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;assert sha(e.numpy())==d["native_error_sha"]
   wb=sha(W.numpy());assert wb==d["teacher_w_before"]
   z=torch.from_numpy(dec(d["projected"]));tile=max(1,(4<<20)//(4*W.shape[1]))
   for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(z[lo:lo+tile],e),alpha=d["gain"])
   pending=(d["lesson_id"],d["role"],wb,sha(W.numpy()));n+=1
  elif st=="writer"and anchor is not None:
   r=d["receipt"]
   if r["scored"]:assert pending==(r["lesson_id"],r["role"],r["w_before"],r["w_after"]);pending=None
   else:assert pending is None and r["w_before"]==r["w_after"]==sha(W.numpy())
   last=r["w_after"]
  elif st=="inverse_calibration":assert d["source"]not in C;C[d["source"]]=d
  elif st=="packed_calibration":assert d["source"]not in Kc;Kc[d["source"]]=d
  elif st=="packed_only_release":
   assert release is None and d["original_rows"]==36 and d["live_original_vectors"]==0;release=d
  elif st=="packed_actual_read":
   assert (release is None)==(d["mode"]=="source_calibrated");A.append(d)
  elif st=="panel" and d["tag"]in ("rehearsal",*modes):
   k=(d["tag"],d["key"]);assert k not in P;P[k]=d
  elif st=="packed_native_result":assert result is None;result=d
  elif st=="terminal":t=d
 assert t["status"]=="COMPLETE"and result and release and result["original_vectors_released"] and n>0 and pending is None and last==sha(W.numpy())and len(R)==72 and len(C)==len(Kc)==36 and len(P)==152
 K=sorted(C);I=np.arange(36);X=np.stack([R["pre",k][1]for k in K]);Y=np.stack([R["post",k][1]for k in K]);D=X-Y;y=np.array([R["post",k][0]["target"][0]for k in K])
 alphas=np.array([0.,.25,.5,1.]);M=np.stack([margin(score(W,Y+a*D),y)for a in alphas]);best=M.argmax(0);best=np.where(M[best,I]>M[0]+1e-4,best,0)
 rowbank={};modes_codec=("int4","int8","fp16","fp32");wn=np.empty(50257,np.float64)
 for lo in range(0,50257,4096):wn[lo:lo+4096]=upper_norm(W.numpy()[:,lo:lo+4096].astype(np.float64),axis=0)
 decoded={};payload=0;codec_count={}
 for j,k in enumerate(K):
  a,b=(R[p,k][0]for p in ("pre","post"));r=C[k];c=Kc[k]
  assert a["row"]==b["row"]==r["row"]==c["row"]and a["target"]==b["target"]and r["target"]==y[j]and r["row"]not in rowbank
  assert a["positions"]["0"]["feature"]["sha256"]==r["pre_feature_sha"]and b["positions"]["0"]["feature"]["sha256"]==r["post_feature_sha"]and r["alpha"]==alphas[best[j]]and np.max(np.abs(M[:,j]-r["margins"]))<1e-10
  delta=(D[j]*alphas[best[j]]).astype(np.float32);assert np.array_equal(dec(r["delta"]),delta);rowbank[r["row"]]=r
  assert c["original_sha"]==sha(delta)
  if not np.any(delta):
   mask=np.packbits(np.signbit(delta)).tobytes()if np.signbit(delta).any()else b""
   assert c["mode"]=="signed_zero"and c["payload_bytes"]==len(mask) and c["error_bound"]==0 and c["exact"]and c["mask_sha"]==hashlib.sha256(mask).hexdigest()
   restored=(np.unpackbits(np.frombuffer(mask,np.uint8))[:516].astype(np.uint32)<<31).view(np.float32)if mask else np.zeros(516,np.float32)
   assert sha(restored)==sha(delta);decoded[r["row"]]=(restored,0.,True,"signed_zero");payload+=len(mask)
  else:
   v=[]
   for mode in modes_codec:
    q,meta=encode(delta,mode);_,cert=check_cert(W,wn,Y[j].astype(np.float32),q,meta["error_bound"]);same_cert(cert,c["all_source_modes"][mode]);v.append((q,meta,cert))
   q,meta,cert=next((x for x in v if x[2]["certified"]),v[-1]);assert c["mode"]==meta["mode"]and c["payload_bytes"]==meta["payload_bytes"]and c["payload_sha"]==meta["encoded_sha256"]and c["error_bound"]==meta["error_bound"]and c["source_certified"]==cert["certified"]
   assert c["exact"]==(sha(q)==sha(delta));decoded[r["row"]]=(q,meta["error_bound"],c["exact"],meta["mode"]);payload+=meta["payload_bytes"]
  codec_count[c["mode"]]=codec_count.get(c["mode"],0)+1
 assert payload==result["payload_bytes"]==release["payload_bytes"]
 screen={};cert_counts={}
 for r in A:
  mode=r["mode"];sid=r["source"];row=r["row"];p=P[mode,sid];base=P["rehearsal",sid]
  assert mode in ("source_calibrated","packed")and r["position"]==0 and r["current_fact"]and r["eventful"] and selected(p)==selected(base)==row
  q=rowbank[row];assert q["source"]==r["calibration_source"];b=dec(r["base"]);delta=dec(q["delta"])
  if mode=="source_calibrated":
   expected=b+delta;assert r["correction_allowed"]and r["codec_status"]=="fp32_original"and r["certificate"] is None
  else:
   v,err,exact,codec=decoded[row]
   z,cert=check_tight(W,wn,b,v,err);same_tight(cert,r["certificate"]);allowed=bool(cert["tight_cert"]or exact)
   expected_codec="signed_zero"if codec=="signed_zero"else "exact_packed"if exact else "certified_packed"if allowed else "uncertified_disabled"
   assert r["correction_allowed"]==allowed and r["codec_status"]==expected_codec;expected=z if allowed else b
   if allowed:assert int((torch.from_numpy(z)@W).argmax())==int((torch.from_numpy(b+delta)@W).argmax())
   cert_counts[r["codec_status"]]=cert_counts.get(r["codec_status"],0)+1
  assert sha(expected)==sha(dec(r["actual"]))
  screen.setdefault((mode,sid),[]).append(r)
 records=[];mx=0.;verified=0;F=("actual","ranks","events","receipts","scoped","owner_after","sidecar_after")
 for (mode,k),p in P.items():
  b=P["future_stock",k]if mode.startswith("future")else P["rehearsal",k]
  assert p["owner_after"]==b["owner_after"]==result["owner"]and p["sidecar_after"]==b["sidecar_after"]
  if mode in ("stock_repeat","future_packed"):assert all(p[f]==b[f]for f in F)
  if mode.startswith("future"):assert selected(p)is None and (mode,k)not in screen
  for rank in p["ranks"]:
   if not rank["eventful"]:continue
   pos=rank["position"];features=[dec(e["read"])for e in p["events"]if e["stage"]=="decoder_component"and e["pos"]==pos]
   got=[x for x in features if dig(x)==rank["feature_sha256"]];assert len(got)==1
   raw=base64.b64decode(rank["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==rank["score_f32_sha256"]
   S=score(W,got[0][None,:].astype(np.float64))[0];observed=np.frombuffer(raw,np.float32);err=float(np.max(np.abs(S-observed)));mx=max(mx,err);assert err<3e-5 and int(observed.argmax())==rank["winner"]
   if pos==0 and mode in ("source_calibrated","packed"):
    matches=[r for r in screen[mode,k]if dig(dec(r["actual"]))==rank["feature_sha256"]];assert matches
    base_rank=b["ranks"][0];assert base_rank["eventful"]and all(dig(dec(r["base"]))==base_rank["feature_sha256"]for r in matches);verified+=1
  ok=p["actual"]["decision_ids"]==p["expected"] and p["actual"]["learned_eos"]and p["actual"]["eventless_decisions"]==0
  assert bool(ok)==bool(p["exact"])
  records.append(dict(mode=mode,key=k,exact=bool(p["exact"]),first=bool(p["ranks"]and p["ranks"][0]["eventful"]and p["ranks"][0]["winner"]==p["ranks"][0]["target"]),EOS=bool(p["actual"]["learned_eos"]),eval_ticks=p["actual"]["physical_ticks"]))
 assert verified==72
 summary={}
 for mode in ("rehearsal",*modes):
  q=[r for r in records if r["mode"]==mode];assert len(q)==(4 if mode.startswith("future")else 36)
  summary["stock"if mode=="rehearsal"else mode]=dict(n=len(q),exact=sum(r["exact"]for r in q),first=sum(r["first"]for r in q),EOS=sum(r["EOS"]for r in q),eval_ticks=sum(r["eval_ticks"]for r in q))
 assert summary==result["modes"]==t["inverse_modes"]
 return dict(status="INDEPENDENT_Y173_PACKED_ONLY_NATIVE_PASS",seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=n,actual_read_corrections=len(A),verified_actual_first_reads=verified,max_full_score_error=mx,payload_bytes=payload,source_codec_count=codec_count,packed_runtime_status=cert_counts,unsupported_actual_future_exact=True,original_vectors_released=True,summary=summary,records=records,execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.raw)
 with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
 print(r["seed"],r["summary"],r["packed_runtime_status"],r["payload_bytes"])
if __name__=="__main__":main()
