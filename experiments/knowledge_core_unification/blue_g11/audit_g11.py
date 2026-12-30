"""Independent detached G11 raw auditor (stdlib). Never constructs a native owner."""
import argparse,base64,collections,hashlib,json,math,struct
from pathlib import Path
ARMS=("stock","key_only","source_cue","common_cue_sham")
def req(x,m):
 if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def decode(x,n=None):
 b=base64.b64decode(x["b64"],validate=True)
 req(sha(b)==x["sha256"]and x["dtype"]=="float32"and len(b)%4==0,"actual tensor receipt")
 z=struct.unpack("<"+"f"*(len(b)//4),b)
 req(n is None or len(z)==n,"actual vector shape");req(all(map(math.isfinite,z)),"finite raw tensor")
 return z
def norm(a):return math.sqrt(sum(x*x for x in a))
def cosine(a,b):
 n=norm(a)*norm(b);return sum(x*y for x,y in zip(a,b))/n if n else None
def check_scores(r):
 n=0;margins=[]
 for x in r["ranks"]:
  b=base64.b64decode(x["score_f32_b64"],validate=True);req(sha(b)==x["score_f32_sha256"]and len(b)==50257*4,"actual full vocabulary score SHA")
  v=struct.unpack("<50257f",b);req(all(map(math.isfinite,v)),"finite full scores");n+=1
  if not x["eventful"]:continue
  winner=max(range(len(v)),key=v.__getitem__);req(winner==x["winner"],"actual FP32 argmax mismatch")
  t=x.get("target")
  if t is not None:
   req(0<=t<len(v),"actual target range")
   worse=sum(z>v[t]for z in v)+1;ties=sum(z==v[t]for z in v)
   req(x["worst_rank"]==worse+ties-1,"actual target worst tie rank mismatch")
   if r["exact"]:margins.append(v[t]-max(z for i,z in enumerate(v)if i!=t))
 decisions=r["actual"]["decision_ids"]
 exact=decisions==r["expected"]and r["actual"]["learned_eos"]and r["actual"]["eventless_decisions"]==0
 req(bool(r["exact"])==bool(exact),"free decision/EOS exact mismatch")
 return n,margins
def phys(r):return [e for e in r["events"]if e["stage"]=="physical"]
def audit(path,partial=False):
 raw=path.read_bytes();req(raw.endswith(b"\n"),"complete JSONL boundary")
 a=[json.loads(l)for l in raw.splitlines()];req(a[0]["stage"]=="start","start receipt")
 start=a[0];cases={r["key"]:r for r in start["cases"]};req(len(cases)==12 and tuple(start["arms"])==ARMS,"frozen source panel")
 out=dict(seed=start["seed"],runtime=start["runtime"],raw_sha=sha(raw),lines=len(a),arms={})
 for arm in ARMS:
  rr=[r for r in a if r.get("arm")==arm];ts=[r for r in rr if r["stage"]=="arm_terminal"]
  if not ts:
   req(partial,"missing full arm terminal");continue
  req(len(ts)==1 and ts[0]["status"]=="COMPLETE","one terminal per arm");t=ts[0]
  writers=[r for r in rr if r["stage"]=="writer"];req(len(writers)==144,"actual 144 writer positions")
  waves=[r for r in rr if r["stage"]=="training"];req(len(waves)==3 and all(w["physical_ticks"]==240 and w["expected_positions"]==48 for w in waves),"actual fixed clock/teacher dose")
  for i,w in enumerate(waves):
   z=[r["receipt"]for r in writers if r["wave"]==w["wave"]];req(len(z)==48 and sum(r["scored"]for r in z)==w["scored"]and w["scored"]+w["eventless"]==48,"actual writer count")
   d=t["doses"][i]
   for source,target in (("w_applied","actual_W_applied_norm_sum"),("actual_applied_norm","actual_mesh_vector_encoder_applied_norm_sum"),("mesh_applied","actual_mesh_applied_norm_sum"),("temporal_applied","actual_temporal_applied_norm_sum")):
    req(abs(sum(r[source]for r in z)-d[target])<1e-10,"actual applied dose mismatch")
  wpath=sum(r["receipt"]["w_applied"]for r in writers);req(abs(wpath-t["total_W_path"])<1e-10,"actual W path mismatch")
  rel=[r for r in rr if r["stage"]=="relation_write"];ca=[r for r in rr if r["stage"]=="ca3_write"];tr=[r for r in rr if r["stage"]=="relation_trace"]
  req(len(rel)==len(ca)==len(tr)==72,"actual CA3 and trace receipts")
  groups=collections.defaultdict(collections.Counter)
  for z,c,k in zip(rel,ca,tr):
   req(z["source"]==c["key"]==k["source"]and z["row"]==c["selected"]==k["row"]and z["query_sha"]==c["q"]["sha256"]and z["actual_stimulus_ids"]==c["stimulus_ids"],"actual CA3 source/query/row/trace join")
   req(z["raw_sha"]==sha(cases[c["key"]]["prompt"].encode())and set(z["actual_stimulus_ids"])<=set(cases[c["key"]]["prompt_ids"]),"actual literal source join")
   req(c["response_content_ids"]==cases[c["key"]]["response_ids"]and c["n_after"]-c["n_before"]==int(z["new"]),"actual teacher/writer join")
   groups[c["selected"]][str(c["response_content_ids"][0])]+=1
  panels=[r for r in rr if r["stage"]=="panel"];pre={r["key"]:r for r in panels if r["tag"]=="pre"};post={r["key"]:r for r in panels if r["tag"]=="post"}
  req(len(pre)==len(post)==8,"complete native free inventory");score_n=0;m=[]
  for r in panels:
   q,mg=check_scores(r);score_n+=q
   if r["tag"]=="post":m+=mg
   req(len(phys(r))==r["actual"]["physical_ticks"],"actual physical frames/ticks")
  for tag,group in (("pre",pre),("post",post)):
   req(len({r["owner_after"]for r in group.values()})==1 and len({r["W_after"]for r in group.values()})==1 and len({r["sidecar_after"]for r in group.values()})==1,"same group owner/W/sidecar restoration")
  req(all(r["owner_after"]==start["owner"]and r["W_after"]==start["W"]for r in pre.values()),"same pristine owner across arms")
  geo=[r for r in rr if r["stage"]=="source_transport"]+[q for r in panels for q in r["geometry"]if q["stage"]=="source_transport"]
  ang=[];ne=[]
  for e in geo:
   x,y=decode(e["input"],64),decode(e["delivered"],64)
   if e["status"]=="transported":
    c=cosine(x,y);req(c is not None,"actual nonzero transport")
    ang.append(math.acos(max(-1,min(1,c))));ne.append(abs(norm(y)/norm(x)-1))
    req(abs(ang[-1]-.35)<2e-6 and ne[-1]<2e-6,"actual sensory angle and norm")
   else:req(x==y,"stock/zero source geometry unchanged")
  pairrows=[]
  for v in (0,2):
   x,y=post[f"A-0-{v}"],post[f"A-1-{v}"]
   def pole(r):return next(e for e in r["events"]if e["stage"]=="ca3_cleanup")
   p,q=pole(x),pole(y)
   def read(r):return next(e["read"]for e in r["events"]if e["stage"]=="decoder_component"and e["pos"]==0)
   if arm!="stock":
    for r,s in ((x,p),(y,q)):
     rows=[e for e in r["geometry"]if e["stage"]=="selected_provenance"]
     contexts=[e for e in r["geometry"]if e["stage"]=="actual_apical_context"]
     cues=[e for e in r["geometry"]if e["stage"]=="actual_apical_cue"and e["position"]==0]
     req(len(rows)==1 and rows[0]["actual_selected"]==s["top_index"]and rows[0]["pole_sha"]==s["pole"]["sha256"],"actual selected witness")
     req(contexts and all(e["row"]==s["top_index"]and e["status"]=="unique"for e in contexts),"actual unique source apical context")
     req(cues and all(e["cue"]["sha256"]==s["pole"]["sha256"]for e in cues),"actual native pos0 row cue")
   pairrows.append(dict(variant=v,poles=[p["top_index"],q["top_index"]],pole_cosine=cosine(decode(p["pole"],64),decode(q["pole"],64)),both_exact=x["exact"]and y["exact"],decisions=[x["actual"]["decision_ids"],y["actual"]["decision_ids"]],first_read_exact=read(x)["sha256"]==read(y)["sha256"],first_score_exact=x["ranks"][0]["score_f32_sha256"]==y["ranks"][0]["score_f32_sha256"],aligned_physics_equal=sum(u==v for u,v in zip(phys(x),phys(y))),ticks=[len(phys(x)),len(phys(y))]))
  out["arms"][arm]=dict(w_train_ticks=sum(w["physical_ticks"]for w in waves),actual_w_path=wpath,scored=sum(w["scored"]for w in waves),actual_ca3_writes=len(ca),rows=t["rows"],trace_status=t["trace_statuses"],row_teacher_counts={k:dict(v)for k,v in groups.items()},pre_exact=sum(r["exact"]for r in pre.values()),post_exact=sum(r["exact"]for r in post.values()),held_exact=sum(r["exact"]for r in post.values()if r["split"]=="heldout"),post_first_eventful=sum(r["ranks"][0]["eventful"]for r in post.values()),full_score_arrays=score_n,eval_ticks=sum(len(phys(r))for r in panels),min_post_exact_margin=min(m)if m else None,transports=len(geo),actual_transported=len(ang),angle_range=[min(ang),max(ang)]if ang else None,norm_error_max=max(ne)if ne else None,red_tan_pairs=pairrows)
 if not partial:
  z=a[-1];req(z["stage"]=="terminal"and z["status"]=="COMPLETE"and z["same_owner"]and len(out["arms"])==4,"exact full native terminal")
  c=out["arms"]["source_cue"]["actual_w_path"];s=out["arms"]["common_cue_sham"]["actual_w_path"];match=max(c,s)>0 and abs(c-s)<=.05*max(c,s)
  req(match==z["actual_W_path_matched"],"represented update-dose agreement")
  out["terminal"]=dict(status=z["status"],same_owner=z["same_owner"],actual_W_path_matched=match,relative_W_path_difference=abs(c-s)/max(c,s),wall_s=z["wall_s"],peak_rss=z["peak_rss"],release_permitted=False)
 return out
if __name__=="__main__":
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--partial",action="store_true");a=p.parse_args();print(json.dumps(audit(a.raw,a.partial),sort_keys=True,indent=2))
