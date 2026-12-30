"""One fixed dual/top3-rival feasibility diagnostic on exact P59 teacher archive."""
import argparse,hashlib,inspect,json,math,os,sys
from collections import Counter
from pathlib import Path
import numpy as np
import torch

P66=Path(os.environ.get("P66_DIR",str(Path(__file__).resolve().parent.parent/"purple_adaptive_global_credit_v66")))
sys.path.insert(0,str(P66))
from credit import (require,EOS,V,margins,protect,select_anchors,apply_matched,REL_DOSE_TOL)
from replay_p59 import (load,file_sha,tensor_sha,decode,anchor_scores,measured,PROJECTOR_SHA)
from pareto import (rivals,propose,ACTUAL_MARGIN_TOL,MIN_DIRECTION_GAIN)

P66_PINS={"credit.py":"fee92609daccb251d4950f94e44569552bae8314bab2d755c4ea9dc49f1e9706",
"replay_p59.py":"58f71f1b1d2c802ba8d1233014b111f48c745f23b8052aa71a56203b1b22b3b0",
"RESULTS.json":"986b8e7c74f52ff5b60e02164b5019edd83ce86a172fe1c75a13c90412c47f5a"}

def augment(W,x,t,r,rs,anchors,old):
    z=measured(W,x,t,r,anchors,old);s=x@W
    z["fixed_margins"]={str(j):float(s[t]-s[j])for j in rs}
    z["post_global_rival_outside_frozen"]=z["global_rival"]not in rs
    return z

def pair_compare(c,b,target):
    delta={r:c["fixed_margins"][r]-b["fixed_margins"][r]for r in c["fixed_margins"]}
    g=c["global_margin"]-b["global_margin"];n=c["non_eos_margin"]-b["non_eos_margin"]
    eos=c["eos_margin"]-b["eos_margin"]if target!=EOS else None
    return {"fixed_margin_delta":delta,"all_fixed_strictly_better":all(x>ACTUAL_MARGIN_TOL for x in delta.values()),
            "true_global_margin_delta":g,"true_non_eos_margin_delta":n,"EOS_margin_delta":eos,
            "true_all_strictly_better":g>ACTUAL_MARGIN_TOL and n>ACTUAL_MARGIN_TOL and (eos is None or eos>ACTUAL_MARGIN_TOL),
            "new_teacher_correct":c["winner"]==target and b["winner"]!=target,
            "lost_teacher_correct":c["winner"]!=target and b["winner"]==target}

def summarize(rows):
    out={}
    for ph in ("ONSET","STOP"):
        rr=[r for r in rows if r["phase"]==ph]
        feasible=[r for r in rr if r["certificate"]["status"]=="FEASIBLE"]
        qualified=[r for r in feasible if r["mechanical_comparison_qualified"]]
        comp=[r for r in rr if "post"in r["arms"].get("protected_ce",{}) and "post"in r["arms"].get("angle_sham",{})]
        stats={"positions":len(rr),"strict_proposal_eligible":sum(r["admission"]["eligible"]for r in rr),"feasibility_status":dict(Counter(r["certificate"]["status"]for r in rr)),
                "feasible_and_matched":len(qualified),"fit_controls_qualified":len(comp),
                "all_fixed_and_true_joint_vs_both":sum(all(r["comparison"][b]["all_fixed_strictly_better"]and r["comparison"][b]["true_all_strictly_better"]for b in ("protected_ce","angle_sham"))for r in qualified),
                "global_post_rival_outside_frozen":sum(r["arms"]["pareto_candidate"]["post"]["post_global_rival_outside_frozen"]for r in qualified),
                "arm_metrics_matched_candidate_subset":{},"all_measured_control_metrics":{}}
        for b in ("protected_ce","angle_sham"):
            pairs=[r["comparison"][b]for r in qualified]
            stats["vs_"+b]={"fixed_all_improved":sum(z["all_fixed_strictly_better"]for z in pairs),
                "true_all_improved":sum(z["true_all_strictly_better"]for z in pairs),
                "new_correct":sum(z["new_teacher_correct"]for z in pairs),
                "lost_correct":sum(z["lost_teacher_correct"]for z in pairs),
                "global_margin_worse":sum(z["true_global_margin_delta"]<-ACTUAL_MARGIN_TOL for z in pairs),
                "non_eos_margin_worse":sum(z["true_non_eos_margin_delta"]<-ACTUAL_MARGIN_TOL for z in pairs),
                "EOS_margin_worse":sum(z["EOS_margin_delta"] is not None and z["EOS_margin_delta"]<-ACTUAL_MARGIN_TOL for z in pairs)}
        def metric(name,subset):
            zz=[r["arms"][name]for r in subset if "post"in r["arms"].get(name,{})]
            sub=[r for r in subset if "post"in r["arms"].get(name,{})]
            drift=[z["post"]["prior_anchor_max_full_score_drift"]for z in zz if z["post"]["prior_anchor_n"]]
            return {"n":len(zz),"actual_W_path_sum":sum(z["dose"]["actual_norm"]for z in zz),
                    "max_relative_dose_error":max([z["dose"]["rel_error"]for z in zz],default=None),
                    "post_teacher_correct":sum(z["post"]["winner"]==r["target"]for z,r in zip(zz,sub)),
                    "max_prior_anchor_score_drift":max(drift,default=None),
                    "prior_anchor_winner_changes":sum(z["post"]["prior_anchor_winner_changes"]for z in zz)}
        for name in ("stock","protected_ce","angle_sham","pareto_candidate"):
            stats["arm_metrics_matched_candidate_subset"][name]=metric(name,qualified)
            stats["all_measured_control_metrics"][name]=metric(name,rr)
        stats["candidate_vs_P66_global_margin_better"]=sum(r["arms"]["pareto_candidate"]["post"]["global_margin"]>r["p66_candidate"]["global_margin"]+ACTUAL_MARGIN_TOL for r in qualified)
        stats["candidate_vs_P66_nonEOS_margin_better"]=sum(r["arms"]["pareto_candidate"]["post"]["non_eos_margin"]>r["p66_candidate"]["non_eos_margin"]+ACTUAL_MARGIN_TOL for r in qualified)
        stats["candidate_vs_P66_recomputed_global_margin_worse"]=sum(r["arms"]["pareto_candidate"]["post"]["global_margin"]<r["p66_candidate"]["global_margin"]-ACTUAL_MARGIN_TOL for r in qualified)
        stats["candidate_vs_P66_new_correct"]=sum(r["arms"]["pareto_candidate"]["post"]["winner"]==r["target"] and r["p66_candidate"]["winner"]!=r["target"]for r in qualified)
        out[ph]=stats
    return out

def run(raw,audit):
    from ziwago.cortex.spiking_language import _update_projector
    for p,s in P66_PINS.items():require(file_sha(P66/p)==s,"P66 source/result pin")
    require(file_sha(inspect.getsourcefile(_update_projector))==PROJECTOR_SHA,"native writer source")
    p66=json.loads((P66/"RESULTS.json").read_text())
    require(len(p66["rows"])==48 and p66["strict_release"] is False,"P66 strict")
    cert,rows=load(raw,audit)
    d=rows[0][0]["read"]["shape"][0];raw=Path(raw)
    W=torch.from_file(str(raw/"initial-W.f32"),shared=False,size=d*V,dtype=torch.float32).reshape(d,V)
    require(tensor_sha(W)==cert["initial_W_sha"],"original native W")
    out=[];history=[]
    for i,((r,admission,witness),previous)in enumerate(zip(rows,p66["rows"])):
        require(not admission["eligible"] and admission==previous["admission"],"native strict no admission")
        require(r["lesson_id"]==previous["lesson_id"] and r["W_before"]==previous["pre_W_sha"]==tensor_sha(W),"same stock pre-W")
        x=decode(r["read"],d);e=decode(r["writer"]["error"],V);s=decode(r["scores"],V)
        require(torch.equal(x@W,s) and margins(s,r["target"])==r["margin"],"actual read/scores")
        ce=-torch.softmax(s,dim=0);ce[r["target"]]+=1;require(torch.equal(ce,e),"actual CE")
        pre=margins(s,r["target"]);rs=rivals(s,r["target"]);global_rival=pre["global_rival"]
        require(global_rival in rs,"global rival absent")
        a=select_anchors(history,r["source"]);old=anchor_scores(W,a);p,proj=protect(x,a)
        require([z["read_sha"]for z in a]==[z["read_sha"]for z in previous["prior_observation_anchors"]] and proj==previous["projection"],"same chronological observation anchors")
        ob={"position":i,"lesson_id":r["lesson_id"],"source":r["source"],"phase":r["phase"],"target":r["target"],"admission":admission,
            "pre":pre,"pre_W_sha":r["W_before"],"source_witness":witness,"frozen_rivals":rs,"projection":proj,"arms":{},"comparison":{},
            "p66_candidate":previous["arms"].get("margin_candidate",{}).get("post"),"mechanical_comparison_qualified":False}
        gain=r["writer"]["gain"];dose=r["w_applied"]
        if p is None:
            ob["certificate"]={"status":"NO_PROTECTED_COMPONENT"}
        else:
            cand,sham,certificate=propose(e,r["target"],rs,pre["global_margin"],[z["target"]for z in a])
            ob["certificate"]=certificate
            for name,err in (("protected_ce",e),("angle_sham",sham),("pareto_candidate",cand)):
                if err is None:continue
                wp,b=apply_matched(W,p,err,gain,dose,_update_projector)
                record={"dose":b}
                if wp is not None:
                    record["post"]=augment(wp,x,r["target"],global_rival,rs,a,old);del wp
                    if name=="protected_ce":
                        require(record["post"]["full_score_sha"]==previous["arms"][name]["post"]["full_score_sha"] and record["post"]["prior_anchor_score_sha"]==previous["arms"][name]["post"]["prior_anchor_score_sha"],"exact P66 protected control")
                ob["arms"][name]=record
            ob["mechanical_comparison_qualified"]=cand is not None and all(z["dose"]["qualified"]for z in ob["arms"].values())
            if ob["mechanical_comparison_qualified"]:
                c=ob["arms"]["pareto_candidate"]["post"]
                for name in ("protected_ce","angle_sham"):ob["comparison"][name]=pair_compare(c,ob["arms"][name]["post"],r["target"])
        rawdose,applied=_update_projector(W,x,e,gain,optimizer="sgd",weight_decay=0.)
        require(abs(applied-dose)<1e-8 and abs(rawdose-r["writer"]["raw_norm"])<1e-8 and tensor_sha(W)==r["W_after"],"stock chain advancement")
        ob["arms"]["stock"]={"dose":{"qualified":True,"gain":gain,"actual_norm":applied,"rel_error":abs(applied-dose)/dose},
                             "post":augment(W,x,r["target"],global_rival,rs,a,old)}
        require(ob["arms"]["stock"]["post"]["full_score_sha"]==previous["arms"]["stock"]["post"]["full_score_sha"],"exact P66 stock control")
        history.append({"source":r["source"],"phase":r["phase"],"lesson_id":r["lesson_id"],"target":r["target"],"read":x,"read_sha":r["read"]["sha256"]})
        out.append(ob)
        print(f"{i+1}/48 {r['phase']} {ob['certificate']['status']} mechanical={ob['mechanical_comparison_qualified']}",flush=True)
    require(tensor_sha(W)==cert["final_W_sha"] and file_sha(raw/"initial-W.f32")==cert["initial_W_sha"],"final private stock lineage")
    return {"scope":"actual archived teacher observations, one-step independent detached Pareto feasibility, no runtime admission",
            "strict_teacher_eligible":0,"strict_owner_parity":False,"A_qualified":False,"release":False,"new_native_training_ticks":0,
            "fixed_direction_gain":MIN_DIRECTION_GAIN,"p66_pins":P66_PINS,"native_writer_sha":PROJECTOR_SHA,
            "summary":summarize(out),"rows":out}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("audit",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    a.out.write_text(json.dumps(run(a.raw,a.audit),indent=2,sort_keys=True,allow_nan=False)+"\n")
