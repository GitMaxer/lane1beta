"""P59 exact stock-chain reconstruction and isolated per-position P66 counterfactuals."""
import argparse,base64,gzip,hashlib,inspect,json,math
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from credit import (V,EOS,require,gate,margins,bounded_directions,angle,select_anchors,
                    protect,apply_matched,REL_DOSE_TOL)

PINS={"teacher.jsonl.gz":"e03d13b1a5feecb0724e1ff11f478304c9b337d37a4071d37718b3b43c28506c",
"initial-W.f32":"66e1d69536954b8304dd1e7ed77d3bb70473e83f3272deb4709f8577ef35c9db",
"capture.waves.jsonl":"e574330800e5319d9b05829d3e20f54e6b9d237260131d0ea3639f97e8e53a92",
"capture.json":"83f3c520ded7887ed838a09d21dff4ce9e503ea6f071752d55634897785fe9c7",
"AUDIT.json":"1ddff5e0d7129a7013f45533c5639152f88b4844960431964f27da05ae63f800"}
PROJECTOR_SHA="42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8"

def sha(b):return hashlib.sha256(b).hexdigest()
def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb")as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def tensor_sha(x):return sha(memoryview(x.detach().cpu().contiguous().numpy()).cast("B"))
def decode(r,n):
    b=base64.b64decode(r["b64"],validate=True)
    require(r["dtype"]=="float32" and r["shape"]==[n] and len(b)==n*4 and sha(b)==r["sha256"],"invalid archived tensor")
    x=torch.frombuffer(bytearray(b),dtype=torch.float32)
    require(bool(torch.isfinite(x).all()),"nonfinite actual tensor")
    return x
def strip_b64(x):
    if isinstance(x,dict):return {k:strip_b64(v)for k,v in x.items()if k!="b64"}
    if isinstance(x,list):return [strip_b64(z)for z in x]
    return x
def one(items,msg):
    require(len(items)==1,msg);return items[0]

def load(raw,audit_path):
    raw=Path(raw);audit_path=Path(audit_path)
    for name,p in PINS.items():
        path=audit_path if name=="AUDIT.json" else raw/name
        require(file_sha(path)==p,"archive pin: "+name)
    doc=json.loads(audit_path.read_text())
    require(doc["control_seed"]==2963 and doc["captured_positions"]==doc["W_replay_exact"]==doc["all_full_scores_exact"]==48 and doc["teacher_receipt_parity"] and doc["free_panel_behavior_parity"],"P59 exact W/full-score diagnostic")
    require(doc["strict_owner_parity"] is False and doc["strict_gate"]=="FAIL_UNLOCALIZED_POST_OWNER_DIGEST" and len(doc["owner_mismatches"])==22 and doc["release"] is False,"P59 strict owner boundary")
    run=json.loads((raw/"capture.json").read_text())
    require(run["seed"]==2963 and run["route"]=="context" and run["credit"]=="stock" and run["release"] is False,"stock capture pin")
    A=run["panels"]["A1"]
    require(len(A)==16 and sum(r["exact"]for r in A)==0,"A admission boundary")
    waves=[json.loads(l)for l in (raw/"capture.waves.jsonl").read_text().splitlines()]
    require(len(waves)==1,"one observed wave")
    records=waves[0]["records"]
    with gzip.open(raw/"teacher.jsonl.gz","rt")as f:rows=[json.loads(l)for l in f]
    require(len(rows)==len(doc["teacher_rows"])==48 and len({(r["lesson_id"],r["position"])for r in rows})==48,"one-use teacher inventory")
    out=[];previous=None;seen=set()
    for r,proof in zip(rows,doc["teacher_rows"]):
        # Every archived field agrees with P59 independently replayed metadata.
        for k,v in strip_b64(r).items():require(proof[k]==v,"P59 certificate mismatch: "+k)
        source=r["source"];lesson=r["lesson_id"];pos=r["position"]
        require(r["owner_initial"]==run["pristine"] and previous in (None,r["W_before"]),"actual stock owner/W lineage")
        previous=r["W_after"]
        def pick(stage,**fields):
            return one([z for z in records if z["stage"]==stage and all(z.get(k)==v for k,v in fields.items())],stage)
        q=pick("relation_query_begin",source=source)
        sel=pick("relation_selected",source=source)
        reg=pick("relation_ca3_write",source=source,receipt=r["cue_occurrence"])
        tr=pick("relation_native_trace",source=source)
        transport=pick("relation_token_transport",source=source,pos=pos)
        result=pick("relation_token_result",source=source,pos=pos)
        apical=pick("relation_apical",source=source,pos=pos)
        writer=pick("writer",lesson_id=lesson,receipt=next(z["receipt"]for z in records if z["stage"]=="writer" and z["lesson_id"]==lesson and z["receipt"]["position"]==pos))
        pair=pick("native_pair_credit",lesson_id=lesson)
        p=one([z for z in pair["actual"]if z["target_position"]==pos],"actual teacher pair")
        require(q["train"] is True and q["receipt"]==r["cue_occurrence"]==reg["receipt"] and q["context"]==reg["context"]==r["context_identity"] and q["operation"]==reg["operation"]==r["writer"]["operation"] and q["key"]==reg["key"]==r["writer"]["cue_key"],"current registered cue and operation")
        require(reg["registry_epoch"]==r["registry_epoch"] and reg["input_raw_sha"]==r["source_raw_sha"] and q["actual_source_ids"]==reg["source_ids"],"source epoch/raw/BPE identity")
        require(sel["object_issued"] is True and sel["source_proposal"] is True,"actual selected rowless object")
        require(transport["target_input"] is False and result["target_input"] is False and apical["onset_target_injected"] is False,"no external target in physical forward")
        require(result["score_f32_sha256"]==r["scores"]["sha256"] and result["score_count"]==V and result["eventful"] is r["eventful"] and transport["prefix"]==result["prefix"]==p["prefix_ids"]==proof["prefix_ids"],"actual score and prefix join")
        require(p["target_token_id"]==r["target"] and p["mesh_event_available"] is r["eventful"] and p["loss_status"]==r["loss_status"] and pair["pair_id"]==p["pair_id"]==proof["pair_id"],"teacher target identity")
        w=writer["receipt"]
        require(w["lesson_id"]==lesson and w["position"]==pos and w["target"]==r["target"] and w["role"]==r["phase"] and w["w_before"]==r["W_before"] and w["w_after"]==r["W_after"] and w["w_applied"]==r["w_applied"],"native writer join")
        # Selected row/fact at actual teacher, not later postwrite registration.
        require(sel["row"] is None and sel["authority"] is False and transport["source_authority"] is False and apical["trace_status"]=="no_authority","recorded selected-row boundary changed")
        require(reg["row"]==tr["row"] and reg["training_response_content_ids"]+[EOS]==tr["actual_training_target_ids"],"postwrite trace join only")
        require(r["target"]==tr["actual_training_target_ids"][pos],"postwrite teacher target join")
        identity=sha(json.dumps([source,q["receipt"],q["context"],reg["registry_epoch"]],ensure_ascii=False,separators=(",",":")).encode())
        witness={"scope":"TRAINING_OBSERVED","eventful":r["eventful"],"teacher_current":True,"source_current":True,"source_match":True,
                 "source_identity":identity,"teacher_source_identity":identity,"selected_source_identity":identity,
                 "position":pos,"target":r["target"],"phase":r["phase"],"prefix":p["prefix_ids"],
                 "observed_onset_target":reg["training_response_content_ids"][0],"score_bytes_verified":True,
                 "selected_row":sel["row"],"source_authority":sel["authority"],"row_current":False,
                 "selected_fact":None,"fact_current":False,"selected_epoch":None,"registry_epoch":r["registry_epoch"],
                 "owner_parity":doc["strict_owner_parity"],"A_qualified":False}
        admission=gate(witness)
        require(not admission["eligible"],"strict actual proposal admission unexpected")
        out.append((r,admission,{"selected_row":sel["row"],"source_authority":sel["authority"],"apical_trace_status":apical["trace_status"],
                    "postwrite_row":reg["row"],"postwrite_admission":reg["admission"],"postwrite_trace_status":tr["status"],"postwrite_fact_status":tr["fact_status"]}))
    return doc,out

def anchor_scores(W,anchors):
    return [a["read"]@W for a in anchors]
def measured(W,read,target,rival,anchors,old_scores):
    s=read@W;result=margins(s,target)
    result["fixed_pre_rival_margin"]=float(s[target]-s[rival]);result["full_score_sha"]=tensor_sha(s)
    ss=anchor_scores(W,anchors);drift=[];changed=0
    for old,new in zip(old_scores,ss):
        drift.append(float((new-old).abs().max()));changed+=int(old.argmax()!=new.argmax())
    result["prior_anchor_n"]=len(old_scores)
    result["prior_anchor_max_full_score_drift"]=max(drift)if drift else None
    result["prior_anchor_winner_changes"]=changed
    result["prior_anchor_score_sha"]=[tensor_sha(q)for q in ss]
    return result

def summarize(rows):
    out={}
    for ph in ("ONSET","STOP"):
        rr=[r for r in rows if r["phase"]==ph]
        qualified=[r for r in rr if r["mechanical_qualified"]]
        d={"positions":len(rr),"strict_teacher_eligible":sum(r["admission"]["eligible"]for r in rr),
           "mechanical_qualified":len(qualified),"pre_correct":sum(r["pre"]["winner"]==r["target"]for r in rr),
           "pre_rival_EOS":sum(r["pre"]["global_rival"]==EOS for r in rr),"turn_nonzero":sum(r.get("direction",{}).get("turn",0)>0 for r in qualified),
           "protected_refusals":Counter(r["projection"]["status"]for r in rr if not r["mechanical_qualified"]),"controls":{}}
        names=("stock","protected_ce","margin_candidate","angle_sham")
        for a in names:
            vals=[r["arms"][a]for r in qualified]
            ds=[z["dose"]["actual_norm"]for z in vals]
            dr=[z["post"]["prior_anchor_max_full_score_drift"]for z in vals if z["post"]["prior_anchor_n"]]
            d["controls"][a]={"matched_positions":len(vals),"actual_W_path_sum":sum(ds),
                    "max_relative_dose_error":max([z["dose"]["rel_error"]for z in vals],default=None),
                    "post_correct":sum(z["post"]["winner"]==r["target"]for z,r in zip(vals,qualified)),
                    "median_global_margin_improvement":float(np.median([z["post"]["global_margin"]-r["pre"]["global_margin"]for z,r in zip(vals,qualified)]))if vals else None,
                    "max_prior_anchor_score_drift":max(dr,default=None),
                    "median_prior_anchor_score_drift":float(np.median(dr))if dr else None,
                    "anchor_winner_changes":sum(z["post"]["prior_anchor_winner_changes"]for z in vals)}
        for base in ("protected_ce","angle_sham"):
            pairs=[(r["arms"]["margin_candidate"]["post"],r["arms"][base]["post"],r)for r in qualified]
            d["candidate_vs_"+base]={"global_margin_better":sum(c["global_margin"]>b["global_margin"]+1e-6 for c,b,r in pairs),
              "global_margin_worse":sum(c["global_margin"]<b["global_margin"]-1e-6 for c,b,r in pairs),
              "EOS_margin_worse":sum(c["eos_margin"]<b["eos_margin"]-1e-6 for c,b,r in pairs if r["target"]!=EOS),
              "nonEOS_margin_worse":sum(c["non_eos_margin"]<b["non_eos_margin"]-1e-6 for c,b,r in pairs),
              "rival_changed":sum(c["global_rival"]!=r["pre"]["global_rival"]for c,b,r in pairs),
              "new_correct":sum(c["winner"]==r["target"] and b["winner"]!=r["target"]for c,b,r in pairs)}
        out[ph]=d
    return out

def replay(raw,audit_path):
    from ziwago.cortex.spiking_language import _update_projector
    require(file_sha(inspect.getsourcefile(_update_projector))==PROJECTOR_SHA,"native writer source pin")
    cert,rows=load(raw,audit_path);raw=Path(raw)
    d=rows[0][0]["read"]["shape"][0]
    require((raw/"initial-W.f32").stat().st_size==d*V*4,"initial W shape")
    W=torch.from_file(str(raw/"initial-W.f32"),shared=False,size=d*V,dtype=torch.float32).reshape(d,V)
    require(tensor_sha(W)==cert["initial_W_sha"],"pre-W exact")
    history=[];out=[]
    for i,(r,admission,witness) in enumerate(rows):
        require(tensor_sha(W)==r["W_before"],"original stock W chain")
        x=decode(r["read"],d);e=decode(r["writer"]["error"],V);s=decode(r["scores"],V)
        require(torch.equal(x@W,s) and margins(s,r["target"])==r["margin"],"actual score bytes/margins")
        ce=-torch.softmax(s,dim=0);ce[r["target"]]+=1
        require(torch.equal(e,ce) and r["writer"]["optimizer"]=="sgd" and r["writer"]["weight_decay"]==0.,"native CE/optimizer")
        pre=margins(s,r["target"]);rival=pre["global_rival"];gain=r["writer"]["gain"];dose=r["w_applied"]
        a=select_anchors(history,r["source"]);old=anchor_scores(W,a)
        p,proj=protect(x,a)
        ob={"position":i,"lesson_id":r["lesson_id"],"source":r["source"],"phase":r["phase"],"target":r["target"],"admission":admission,
            "source_witness":witness,"pre":pre,"pre_W_sha":r["W_before"],"pre_full_score_sha":r["scores"]["sha256"],"projection":proj,
            "prior_observation_anchors":[{"lesson_id":z["lesson_id"],"source":z["source"],"phase":z["phase"],"read_sha":z["read_sha"]}for z in a],
            "prior_pre_score_sha":[tensor_sha(z)for z in old],"mechanical_qualified":False,"arms":{}}
        if p is not None:
            cand,sham,meta=bounded_directions(e,r["target"],rival,pre["global_margin"],[z["target"]for z in a])
            meta.update({"actual_candidate_angle":angle(e,cand),"actual_sham_angle":angle(e,sham),"candidate_error_norm":float(cand.norm()),
                         "sham_error_norm":float(sham.norm()),"stock_error_norm":float(e.norm())})
            ob["direction"]=meta
            for name,err in (("protected_ce",e),("margin_candidate",cand),("angle_sham",sham)):
                wp,b=apply_matched(W,p,err,gain,dose,_update_projector)
                record={"dose":b}
                if wp is not None:
                    record["post"]=measured(wp,x,r["target"],rival,a,old)
                    del wp
                ob["arms"][name]=record
            ob["mechanical_qualified"]=all(z["dose"]["qualified"]for z in ob["arms"].values())
        # advance ONLY original stock W lineage; detached branches destroyed.
        raw_dose,applied=_update_projector(W,x,e,gain,optimizer="sgd",weight_decay=0.)
        require(abs(applied-dose)<1e-8 and abs(raw_dose-r["writer"]["raw_norm"])<1e-8 and tensor_sha(W)==r["W_after"],"stock exact chronological advancement")
        ob["arms"]["stock"]={"dose":{"qualified":True,"gain":gain,"attempts":1,"requested_norm":raw_dose,"actual_norm":applied,"rel_error":abs(applied-dose)/dose},
                              "post":measured(W,x,r["target"],rival,a,old)}
        history.append({"source":r["source"],"phase":r["phase"],"lesson_id":r["lesson_id"],"target":r["target"],"read":x,"read_sha":r["read"]["sha256"]})
        out.append(ob)
        print(f"{i+1}/48 {r['phase']} strict={admission['eligible']} mechanical={ob['mechanical_qualified']} residual={proj['residual_fraction']:.4f}",flush=True)
    require(tensor_sha(W)==cert["final_W_sha"] and file_sha(raw/"initial-W.f32")==PINS["initial-W.f32"],"stock final hash/private source unchanged")
    return {"scope":"retrospective independent same-pre-W rank-one counterfactual on actual archived teacher inputs; no candidate installed, no free answer, no new physical owner",
            "source_pins":PINS,"native_writer_sha":PROJECTOR_SHA,"strict_owner_parity":False,"A_qualified":False,"strict_release":False,"native_new_training_ticks":0,
            "admission_counts":dict(Counter(reason for r in out for reason in r["admission"]["reasons"])),
            "all_stock_W_after_exact":48,"phase_summary":summarize(out),"rows":out}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("audit",type=Path);p.add_argument("--out",required=True,type=Path);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.write_text(json.dumps(replay(a.raw,a.audit),indent=2,sort_keys=True,allow_nan=False)+"\n")
