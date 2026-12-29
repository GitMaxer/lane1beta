#!/usr/bin/env python3
"""Actual current read-only MoE/SLL component qualification of role bridge.
No BPE, Flat owner, learned semantics, CA3 retrieval, full generation or checkpoint.
Synthetic input source and typed role authority; exact native decoder-query aggregation component
and actual physical MoE/SLL scores. No target IDs, readout learning, masks or EOS offsets.
"""
import argparse,base64,hashlib,json,math,os,resource,sys,time,zlib
from pathlib import Path
import numpy as np
from native_role_bridge import Authority,Calibration,ExpressionGrant,Observation,Occurrence,Source,plan,query_sha,RUNTIME,MAIN
PINS={"ziwago/cortex/moe_cortex.py":"8690738c5bd0667d8a13f23a9f4ca4b4592d9779","ziwago/cortex/spiking_language.py":"47a8148f7b1a797b5cf0828a05d866c5f747cc7f","ziwago/organism/trainer_handoff.py":"41e5acfe3715fcfc7648c97ccd3be072fd4df23c","ziwago/organism/flat.py":"7d4d69a8e5e44d7882ed2fc177b017af73b5f449"}
SEED=2851;TICKS=8;GAIN=10.;SCOPE="native_component";IDS=list(range(50257))
def require(x,m):
 if not x:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def blob(p):
 b=p.read_bytes();return hashlib.sha1(("blob "+str(len(b))+"\0").encode()+b).hexdigest()
def available():
 with open("/proc/meminfo")as f:return int(next(x for x in f if x.startswith("MemAvailable:")).split()[1])
def source(repo):
 for p,h in PINS.items():require((repo/p).is_file()and blob(repo/p)==h,"exact current source blob "+p)
 sys.path.insert(0,str(repo))
 import torch
 from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
 from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
 from ziwago.cortex.spiking_language import SpikingLanguageLoop,require_quiescent_prediction_credit
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 require(runtime_source_sha256()==RUNTIME,"exact complete current native runtime")
 require(Path(sys.modules["ziwago"].__file__).resolve()==(repo/"ziwago/__init__.py").resolve(),"native source import")
 return torch,data_sha256,SparselyGatedCorticalMoE,SpikingLanguageLoop,Flat,require_quiescent_prediction_credit
def run(repo):
 start=time.monotonic();torch,digest,MoE,SLL,Flat,quiescent=source(repo)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(SEED)
 require(available()>=4194304,"memory start")
 def guard():
  require(time.monotonic()-start<180 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1258291 and available()>=1572864,"bounded component resource")
 guard()
 # Actual default-initialized native MoE and SLL; no weights or physiological constants modified.
 m=MoE(2,32,64);loop=SLL(m,seed=SEED,collect_telemetry=False);loop.ensure_tokens(IDS);loop.learning_enabled=False
 require(loop.token_ids==IDS and loop.total_updates==0,"full vocabulary initial readout")
 quiescent(loop,"component bridge initial")
 Wpin=digest(loop.w_projector)
 def state():
  return digest({"m":m.export_state_dict(reuse_tensors=True),"sll":loop.export_state_dict(reuse_tensors=True),"rng":torch.get_rng_state()})
 snapshot=m.export_state_dict();ss=loop.export_dynamic_state_dict();rng=torch.get_rng_state().clone()
 owner=state();snapshot_pin=digest(snapshot);sspin=digest(ss)
 def restore():
  quiescent(loop,"component bridge rollback")
  m.load_state_dict(snapshot,remove_missing_attributes=True);loop.load_dynamic_state_dict(ss);torch.set_rng_state(rng)
  require(state()==owner and digest(snapshot)==snapshot_pin and digest(ss)==sspin and digest(loop.w_projector)==Wpin,"exact component rollback")
 def pack(t):
  a=t.detach().cpu().contiguous().numpy();b=a.tobytes();require(np.isfinite(a).all(),"finite packed tensor")
  return {"shape":list(a.shape),"dtype":str(a.dtype),"sha256":sha(b),"b64":base64.b64encode(b).decode()}
 # Actual native Flat._decoder_query static component from current source, not a live Flat owner.
 # Fixed synthetic source support and disjoint context observations; no target or vocabulary label.
 gen=np.random.default_rng(SEED+170);Q,_=np.linalg.qr(gen.standard_normal((64,12)));Q=Q.astype(np.float32)
 chart_proj=Q[:,:16] if Q.shape[1]>=16 else np.linalg.qr(gen.standard_normal((64,16)))[0].astype(np.float32)
 raw_dirs=Q[:,:3].T.copy();raw_chart=[tuple(map(float,x@chart_proj))for x in raw_dirs]
 train=[];verification=[];obs=[]
 for j in range(3):
  for c in range(3):
   raw=torch.from_numpy(raw_dirs[j].copy())
   p1=raw+torch.from_numpy(Q[:,3+c].copy())*.02
   p2=raw-torch.from_numpy(Q[:,6+c].copy())*.02
   with torch.no_grad():q=Flat._decoder_query(raw,[p1,p2])
   v=q.detach().cpu().numpy().copy()
   o=Observation(f"component-observation-{j}-{c}",f"a{j}",f"source-cue-{j}-{c}",1,f"lex-context-{c}",raw_chart[j],tuple(map(float,v)),query_sha(v),owner,RUNTIME,SCOPE)
   (train if c<2 else verification).append(o);obs.append({"observation_id":o.observation_id,"raw":pack(raw),"poles":[pack(p1),pack(p2)],"query":pack(q),"chart":list(raw_chart[j]),"owner":owner,"scope":SCOPE,"anchor_id":o.anchor_id,"context_id":o.context_id})
 cal=Calibration.fit(train,verification,scope=SCOPE)
 require(all(cal.eligible[a] and min(cal.eligible[a])>=.8 for a in cal.eligible),"independent actual component alignment gate")
 require(state()==owner,"calibration mutated component")
 # Explicit typed source fixture, independent registry. No token IDs in source or query records.
 text="alpha beta gamma";raw=text.encode();ctx="typed-scene";q1="request r1 for r0";q2="request r2 for r0"
 src=[Source("fact",1,raw),Source("chart",1,b"typed query chart"),Source("ground",1,b"independent source witness"),Source("q1",1,q1.encode()),Source("q2",1,q2.encode())]
 occurrences=[Occurrence(f"o{j}","fact",1,ctx,f"a{j}",raw_chart[j],(w,raw.index(w.encode()),raw.index(w.encode())+len(w.encode())))for j,w in enumerate(text.split())]
 authority=Authority(src,occurrences,ctx,1)
 def current_role_query(role,query):
  # Explicit role schema in synthetic component fixture, not a parser/answer lookup.
  j={"r1":1,"r2":2}[role]
  return {"schema":"role-query-v1","authority_revision":1,"query_raw":query,"status":"addressed","destination_role":role,"candidates":[authority.occurrences[f"o{j}"].evidence()],"evidence":{"query_chart_sources":["chart"],"edit_rule_sources":[],"grounding_sources":["ground"],"occurrence_sources":[["fact",1]],"event_chart_sources":["fact"]}}
 r1=current_role_query("r1",q1);r2=current_role_query("r2",q2)
 g1=ExpressionGrant(q1,"r1",ctx,"q1",1,(q1,0,len(q1.encode())))
 g2=ExpressionGrant(q2,"r2",ctx,"q2",1,(q2,0,len(q2.encode())))
 base_raw=torch.from_numpy(Q[:,9].copy());p1=base_raw+torch.from_numpy(Q[:,10].copy())*.03;p2=base_raw-torch.from_numpy(Q[:,11].copy())*.03
 with torch.no_grad():base=Flat._decoder_query(base_raw,[p1,p2]).detach().cpu().numpy().copy()
 require(state()==owner,"base query mutated component")
 bad=dict(r1,status="unknown")
 arms=(("stock","stock",r1,current_role_query("r1",q1),g1,0,0,None),
       ("aligned","aligned",r1,current_role_query("r1",q1),g1,0,0,None),
       ("sham","sham",r1,current_role_query("r1",q1),g1,0,0,None),
       ("opposite","opposite",r1,current_role_query("r1",q1),g1,0,0,(r2,current_role_query("r2",q2),g2)),
       ("unsupported","aligned",bad,dict(bad),g1,0,0,None),
       ("no_expression_authority","aligned",r1,current_role_query("r1",q1),None,0,0,None),
       ("continuation","aligned",r1,current_role_query("r1",q1),g1,1,1,None))
 def matrix_weights():
  # Exact witnessed static readout and readily owned native learned matrices; dynamic STP/eligibility restore separately.
  d={"projector":loop.w_projector,"router":m.w_router}
  for i,c in enumerate(m.columns):
   for j,w in (("slow_ff",c.w_ff.w_slow),("dendritic_syn",c.dendrite.w_syn),("apical_gate",c.dendrite.w_apical_gate)):
    d[f"{i}:{j}"]=w
  return digest(d)
 weight_pin=matrix_weights();rows=[];stock=None
 for name,arm,r,cur,g,pos,pc,other in arms:
  guard();restore()
  proposal=plan(base,pos,pc,r,cur,authority,g,cal,owner_sha=owner,runtime_sha=RUNTIME,scope=SCOPE,arm=arm,opposite=other)
  require(proposal.changed==(name in("aligned","sham","opposite")),"component proposal admission")
  q=torch.from_numpy(proposal.query.copy());x=q*GAIN
  frames=[];per_tick=[]
  with torch.no_grad():
   for tick in range(1,TICKS+1):
    context={"tick":tick,"zone_atp":torch.ones(2),"zone_ado":torch.zeros(2),"p_release":1.,"da_phasic":.2,"is_sleep_tick":False,"learning_enabled":False}
    out=m.step(x,learn=False,organism_context=context,require_contiguous_mesh_clock=True)
    require(m.global_clock_tick==tick,"actual component contiguous clock")
    f=tuple(out.zone_event_frames);require(len(f)==1 and f[0].tick_id==tick,"native physical frame identity")
    frames.extend(f)
    per_tick.append({"tick":tick,"mesh_activity":pack(f[0].mesh_activity),"final_source":pack(f[0].mesh_final_source),"spikes":pack(f[0].spikes_by_zone)})
   out.zone_event_frames=tuple(frames)
   logits=loop.predict(out,loop.token_ids)
   read=loop.decoder_input(loop.last_features)
   mirror=(read.to(loop.w_projector)@loop.w_projector).to(logits)
   require(torch.equal(logits,mirror)and logits.shape==(50257,)and bool(torch.isfinite(logits).all()),"full native FP32 competition")
   event=bool(loop.last_spike_nonzero)
   if event:
    top=logits.topk(2).values;winner=int(logits.argmax());margin=float(top[0]-top[1]);eosmargin=float(logits[-1]-logits[:-1].max())
   else:winner=None;margin=None;eosmargin=None
  require(digest(loop.w_projector)==Wpin and matrix_weights()==weight_pin and loop.total_updates==0,"observed weight mutation")
  quiescent(loop,"component bridge prediction")
  row={"arm":name,"status":proposal.status,"changed":proposal.changed,"query":pack(q),"input":pack(x),"role":proposal.role,"anchor_id":proposal.anchor_id,"occurrence_ids":proposal.occurrence_ids,"angle_rad":proposal.angle_rad,"frames":per_tick,"eventful":event,"feature":pack(read),"scores":pack(logits),"winner_observation":winner,"top_margin":margin,"eos_margin":eosmargin,"ticks":TICKS,"weight_pin":weight_pin,"projector_pin":Wpin,"state_before":owner,"state_after":state(),"commit":None,"scope":SCOPE}
  restore();row["restored"]=state();require(row["restored"]==owner,"component restore")
  if name=="stock":stock=row
  if name in("unsupported","no_expression_authority","continuation"):
   for key in("query","input","frames","eventful","feature","scores","winner_observation","top_margin","eos_margin","state_after","restored"):
    require(row[key]==stock[key],"exact stock fallback "+key)
  rows.append(row);print("ARM",name,"eventful",event,"winner",winner,"ticks",TICKS,"restore",True,flush=True)
 guard();payload={"schema":"native-role-bridge-component-evidence-v1","source":{"reference":MAIN,"runtime":RUNTIME,"blob_pins":PINS},"scope":SCOPE,"seed":SEED,"gain":GAIN,"train_updates":0,"full_vocabulary":50257,"native_component_only":True,"no_flat_owner":True,"no_generation_claim":True,"owner_sha":owner,"projector_sha":Wpin,"static_weight_sha":weight_pin,"observations":obs,"calibration":{"rank":cal.rank,"eligible":dict(cal.eligible),"chart_dim":cal.chart_dim},"raw_base":pack(torch.from_numpy(base)),"rows":rows,"terminal":{"status":"PASS","arms":len(rows),"physical_ticks":len(rows)*TICKS,"restored":state()==owner,"rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"seconds":time.monotonic()-start}}
 raw=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
 print("RESULT",sha(raw),len(raw),flush=True);b=base64.b64encode(zlib.compress(raw,9)).decode()
 for j in range(0,len(b),30000):print("RAW_PART",j//30000,b[j:j+30000],flush=True);time.sleep(1.5)
 print("TERMINAL",json.dumps(payload["terminal"],sort_keys=True),flush=True)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--repo",type=Path,required=True);ap.add_argument("--verify-only",action="store_true");a=ap.parse_args()
 if a.verify_only:
  t,*_=source(a.repo.resolve());print(json.dumps({"verify_only":"PASS","torch":t.__version__,"runtime":RUNTIME,"reference":MAIN}));return
 run(a.repo.resolve())
if __name__=="__main__":main()
