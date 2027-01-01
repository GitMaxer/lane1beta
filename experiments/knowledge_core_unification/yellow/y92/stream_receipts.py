"""Streaming independent receipt verifier for Y64/Y72/Y78 acquisition.
Retains small source ledger and compact panel outcomes, not full raw score
arrays. Same numerical/ancestral checks as qualified Y64 reference.
"""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
P=Path(__file__).resolve().parents[1]/"y24"/"audit.py"
s=importlib.util.spec_from_file_location("y92_q8_reference",P);q=importlib.util.module_from_spec(s);s.loader.exec_module(q)
b=q.base;req,arr=b.req,b.arr
PROTOCOLS={"y64":(("stock","gain0"),"INDEPENDENT_Y64_SCALE_GAIN_PASS"),"y72":(("stock","slab","ray","dose"),"INDEPENDENT_Y72_RECEIPT_PASS"),"y78":(("trust","trust_dose"),"INDEPENDENT_Y78_RECEIPT_PASS")}
def audit(path,protocol):
 arms,status=PROTOCOLS[protocol];digest=hashlib.sha256();start=None;terminal=None;proto=None;cases=None;decl=None;gain=None;typed=0;rows=0
 wr=[];tr=[];credit=[];waves=[];anchors=[];rev=[];p={};exact={}
 feature_receipts={};active_features=active_transpose=blocked=joins=held_ticks=0;latest={}
 keep={"relation_ca3_write":wr,"relation_native_trace":tr,"native_pair_credit":credit,"training":waves,"wave_anchor":anchors,"revocation":rev}
 with open(path,"rb")as f:
  for l in f:
   req(terminal is None,"no trailing rows after terminal")
   digest.update(l);r=json.loads(l);stage=r["stage"];rows+=1;typed+=b.check_nested(r)
   if rows==1:req(stage=="gain_protocol","explicit prospective gain protocol first");proto=r;continue
   if rows==2:
    req(stage=="start"and r["seed"]in (3847,3851)and r["arm"]in arms,"actual fixed seed and prospective arm");start=r
    gain=0. if r["arm"]=="gain0"else 1.;req(proto["gain"]==gain,"exact fixed original gain")
    cases={v["key"]:v for v in r["cases"]};decl={d["source_id"]:d for d in r["source_declaration"]}
    req(len(cases)==len(decl)>=144 and len(r["fact_declaration"])==144,"actual distinct source/fact inventory");continue
   req(stage not in ("start","gain_protocol"),"one prospective design")
   if stage in keep:keep[stage].append(r)
   elif stage=="population_gain":
    x=arr(r["before"]);v=arr(r["after"]);sid=r["source"]
    req(x.shape==v.shape==(516,)and not r["target_input"] and not r["execution_permitted"],"actual complete native decoder feature/credit")
    req(x[:384].tobytes()==v[:384].tobytes()and x[512:].tobytes()==v[512:].tobytes(),"all nonpopulation coordinates byte-exact")
    expect=x.copy()
    if r["authorized"]:
     req(r["onset"]and sid is not None and r["gain"]==gain,"actual authorized ONSET source only");expect[384:512]*=gain
     if r["kind"]=="feature":active_features+=1
     else:active_transpose+=1
    else:req(r["gain"]==1.,"no gain on unsupported/eventless/STOP");blocked+=1
    req(expect.tobytes()==v.tobytes(),"exact symmetric actual gain transformation")
    if r["kind"]=="feature":
     feature_receipts.setdefault((bool(r["training"]),sid),set()).add(data_sha256(torch.from_numpy(v.copy())))
     if r["training"]:latest[sid]=(r["after"]["sha256"],r["authorized"],r["onset"])
   elif stage=="margin_guard":
    sid=r["lesson_id"].split("-",2)[2];req(sid in latest,"actual training decoder feature receipt");h,auth,onset=latest[sid]
    req(h==r["feature"]["sha256"]and onset==(r["role"]=="ONSET"),"actual transformed feature reaches represented native projector")
    if r["role"]=="ONSET":req(auth,"all actually scored current training ONSET sources authorized")
    else:req(not auth,"native STOP not attenuated")
   elif stage=="panel" and not r["tag"].startswith("training_probe-"):
    tag,k=r["tag"],r["key"];req((tag,k)not in p and k in cases,"unique actual held/negative panel")
    a=r["actual"];want=cases[k]["response_ids"]+[50256]
    val=(a["decision_ids"]==want and a["learned_eos"]and a["eventless_decisions"]==0 and a["observed_output"].strip()==cases[k]["response"])if cases[k]["response"]is not None else None
    req(val==r["exact"],"actual independent complete native speech");exact[tag,k]=bool(val)
    req(len(r["ranks"])==len(r["receipts"])==len(a["raw_decisions"]),"complete actual decision receipt inventory")
    for rk,rc,d in zip(r["ranks"],r["receipts"],a["raw_decisions"]):
     sc=b.score(rk);req(rk["eventful"]==rc["eventful"]==d["eventful"],"native event")
     if rk["eventful"]:
      req(int(sc.argmax())==rk["winner"]==rc["argmax"]==d["argmax"],"independent full vocabulary winner")
      req(rk["feature_sha256"]in feature_receipts.get((False,k),set()),"actual preceding decoder feature receipt join")
      joins+=1
    if tag in ("negative","revoked"):req(not any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"]),"negative and revoked native authority")
    p[tag,k]=dict(eventful=bool(r["ranks"]and r["ranks"][0]["eventful"]),learned_EOS=bool(a["learned_eos"]),blank=bool(a["decision_ids"]==[50256]and a["learned_eos"]and a["eventless_decisions"]==0 and not a["observed_output"].strip()))
    held_ticks+=a["physical_ticks"]
   elif stage=="terminal":terminal=r
 t=terminal;req(start is not None and t is not None and t["status"]=="COMPLETE"and start["seed"]==t["seed"]and start["arm"]==t["arm"]and t["gain"]==gain,"complete matched native owner")
 req(t["train_ticks"]==2160 and t["rows"]==72 and t["captures"]["events"]==216 and len(wr)==len(tr)==len(credit)==216 and len(waves)==len(anchors)==12,"equal actual physical training and contextual slots")
 for i,(w,a)in enumerate(zip(waves,anchors),1):
  req(w["wave"]==a["wave"]==i and w["physical_ticks"]==180 and w["end_tick"]==a["clock"]==180*i and w["expected_positions"]==36 and w["lessons"]==q.schedule(cases,decl,i),"actual fixed prospective native acquisition source clock/order")
 by={};events=set();source_rows={}
 for i,(w,r,c) in enumerate(zip(wr,tr,credit)):
  sid=w["source"];wave=i//18+1;index=i%18
  req(w["index"]==r["index"]==index and sid==r["source"]and c["wave"]==wave and c["lesson_id"]==f"wave{wave}-{index}-{sid}"and w["row"]==r["row"]and w["key"]==q.key(decl[sid],"q8")and w["stable_key"]==decl[sid]["address"],"actual repeated source/capture/pair order")
  target=cases[sid]["response_ids"]+[50256];req(r["actual_training_target_ids"]==target and w["training_response_content_ids"]+[50256]==target and r["fact_status"]=="QUALIFIED","original native trace")
  req(len(c["actual"])==len(target)and all(z["pair_id"]==c["pair_id"]and z["target_position"]==j and z["target_token_id"]==target[j]and z["prefix_ids"]==target[:j]for j,z in enumerate(c["actual"])),"exact actual pair receipt")
  req(c["pair_id"]not in by and r["event_id"]not in events,"unique actual capture/pair identities")
  if sid in source_rows:req(source_rows[sid]==w["row"]and w["admission"]=="MERGE","same contextual source native row reuse")
  else:req(w["row"]not in source_rows.values()and w["admission"]=="APPEND","new unique contextual row");source_rows[sid]=w["row"]
  events.add(r["event_id"]);by[c["pair_id"]]=dict(source=sid,pair_id=c["pair_id"],native_key=":".join(str(v)for v in (*w["source_ids"],-1,*target)),event_id=r["event_id"],row=w["row"],target=target,credit_json=json.dumps(c["actual"][-1],sort_keys=True,separators=(",",":"),allow_nan=False))
 req(len(source_rows)==72,"72 exact distinct source rows")
 archived=[a for r in anchors for a in r["acquisitions"]];req(len(archived)==216 and all(a==by[a["pair_id"]]for a in archived),"independent exact repeated ledger")
 req(active_features>0 and active_transpose>0 and blocked>0,"actual forward, transpose and negative/STOP gate inventory")
 held=[k for k,v in cases.items()if v["split"]=="held_wrapper"];neg=[k for k,v in cases.items()if v["split"]=="negative"];req(len(rev)==1,"one explicit current source revocation")
 expected={(f"phase-{n}",k)for n in range(1,5)for k in held if int(k.split("-")[1])<2*n}|{("negative",k)for k in neg}|{("revoked",rev[0]["source"])}
 req(set(p)==expected,"actual held and negative inventory")
 phases=[];acquired={}
 for n in range(1,5):
  old=[k for k in held if int(k.split("-")[1])<2*(n-1)]
  new=[k for k in held if 2*(n-1)<=int(k.split("-")[1])<2*n];tag=f"phase-{n}";acquired.update({k:exact[tag,k]for k in new})
  phases.append(dict(phase=n,exact=sum(exact[tag,k]for k in old+new),old=sum(exact[tag,k]for k in old),new=sum(exact[tag,k]for k in new),retained_prior=sum(exact[f"phase-{n-1}",k]and exact[tag,k]for k in old),original_acquired=sum(acquired.values()),original_retained=sum(acquired[k]and exact[tag,k]for k in old+new),eventful=sum(p[tag,k]["eventful"]for k in old+new),learned_EOS=sum(p[tag,k]["learned_EOS"]for k in old+new)))
 req(phases==t["phases"]and phases[-1]==t["metrics"],"independent actual sequential retention")
 negative=sum(v["blank"]for (tag,k),v in p.items()if tag in ("negative","revoked"))
 return dict(status=status,phases=phases,negative_blank_eos=negative,seed=t["seed"],arm=t["arm"],gain=gain,actual_forward_features=active_features,actual_transpose_or_other=active_transpose,unchanged_gated=blocked,actual_decoder_feature_joins=joins,metrics=phases[-1],initial_owner=start["owner"],training_ticks=2160,held_eval_ticks=held_ticks,typed_arrays=typed,raw_bytes=Path(path).stat().st_size,raw_sha256=digest.hexdigest(),execution_permitted=False)
def main():
 p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--protocol",choices=PROTOCOLS,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);d=audit(a.raw,a.protocol)
 with a.out.open("x")as f:json.dump(d,f,indent=2,sort_keys=True);f.write("\n")
 print(json.dumps(d,sort_keys=True))
if __name__=="__main__":main()
