"""Aggregate complete native Q8 owners and matched actual physical evidence."""
import argparse,base64,hashlib,json
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
MODES=("q8","reuse4","leaf_only")
SEEDS=(3319,3343)
def req(v,m):
    if not v:raise RuntimeError(m)
def canon(r):return json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def arr(a):
    b=base64.b64decode(a["b64"],validate=True)
    req(hashlib.sha256(b).hexdigest()==a["sha256"],"exact actual array bytes")
    return np.frombuffer(b,dtype=np.dtype(a["dtype"])).reshape(a["shape"]).copy()
def native(raw):
    h=hashlib.sha256();last_wave=0;cases={};reads={};stats=Counter();phase_stats={};final={};future=[];metrics=[];terminal=None
    with raw.open()as f:
        for l in f:
            r=json.loads(l);s=r["stage"]
            if s=="start":cases={x["key"]:x for x in r["cases"]};targets={x["response_ids"][0]for x in cases.values()if x["split"]=="train"}
            elif s=="wave_anchor":
                last_wave=r["wave"]
                if last_wave<=6:h.update(canon({k:r[k]for k in ("wave","bank","sidecar","fact_counts","index_counts")}))
            elif s in ("writer","relation_token_result","relation_ca3_write","ca3_write")and last_wave<6:h.update(canon(r))
            elif s=="phase_result":metrics.append(r["metrics"])
            elif s=="terminal":terminal=r
            elif s=="panel":
                tag=r["tag"];k=r["key"];rank=r["ranks"][0]if r["ranks"]else None
                if tag in ("phase-1","phase-2","future-1"):
                    h.update(canon({key:r[key]for key in ("tag","key","actual","ranks","events","receipts","exact","sidecar_after")}))
                if tag.startswith("future-"):
                    future.append(dict(tag=tag,key=k,exact=r["exact"]))
                if tag.startswith("phase-"):
                    phase=int(tag.split("-")[1]);c=int(k.split("-")[1]);group="old"if c<2*(phase-1)else"new"
                    d=phase_stats.setdefault(tag,Counter());on=bool(rank and rank["eventful"])
                    uniq=any(e["stage"]=="relation_apical"and e["pos"]==0 and e["trace_status"]=="unique"for e in r["scoped"])
                    sel=any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"])
                    d[group+"_cases"]+=1;d[group+"_onset_eventful"]+=on;d[group+"_any_eventless"]+=r["actual"]["eventless_decisions"]>0
                    d[group+"_learned_EOS"]+=r["actual"]["learned_eos"];d[group+"_first_correct"]+=bool(r["actual"]["decision_ids"]and r["actual"]["decision_ids"][0]==cases[k]["response_ids"][0]);d[group+"_silent_with_unique_trace"]+=not on and sel and uniq
                if tag.startswith("phase-") and rank and rank["eventful"]:
                    matches=[]
                    for ev in r["events"]:
                        if ev["stage"]=="decoder_component"and ev["pos"]==0:
                            a=arr(ev["read"])
                            if data_sha256(torch.from_numpy(a))==rank["feature_sha256"]:matches.append(a.astype(np.float64))
                    req(matches and matches[0].shape==(516,),"actual held native feature hash")
                    vraw=base64.b64decode(rank["score_f32_b64"],validate=True);req(hashlib.sha256(vraw).hexdigest()==rank["score_f32_sha256"],"actual full held logits")
                    v=np.frombuffer(vraw,dtype=np.float32);y=rank["target"];margin=float(v[y])-max(float(v[j])for j in targets if j!=y)
                    reads[tag,k]=(matches[0],margin)
                if tag=="phase-4":
                    onset=bool(rank and rank["eventful"]);sel=any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"]);unique=any(e["stage"]=="relation_apical"and e["pos"]==0 and e["trace_status"]=="unique"for e in r["scoped"])
                    stats["onset_eventful"]+=onset;stats["onset_eventless"]+=not onset;stats["learned_EOS"]+=r["actual"]["learned_eos"];stats["any_eventless"]+=r["actual"]["eventless_decisions"]>0;stats["selected"]+=sel;stats["unique_onset_trace"]+=unique;stats["silent_with_unique_trace"]+=not onset and sel and unique
                    final[k]=dict(exact=r["exact"],expected=cases[k]["response"],actual=r["actual"]["observed_output"],onset_eventful=onset,rank=rank["rank"]if rank else None,learned_EOS=r["actual"]["learned_eos"],native_selected=sel,native_unique_onset_trace=unique)
    req(terminal is not None and terminal["status"]=="COMPLETE" and len(final)==72 and len(future)==6 and len(metrics)==4,"complete actual phase inventory")
    def cos(x,y):return float(x@y/(np.linalg.norm(x)*np.linalg.norm(y)))
    pair=[];prior_drift=[];margin=[]
    for i in range(9):
        for c,d in combinations(range(8),2):
            k1=f"held-{c}-{i}-giver";k2=f"held-{d}-{i}-giver"
            if ("phase-4",k1)in reads and ("phase-4",k2)in reads:pair.append(cos(reads["phase-4",k1][0],reads["phase-4",k2][0]))
        for c in range(6):
            k=f"held-{c}-{i}-giver";t=f"phase-{c//2+1}"
            if (t,k)in reads and ("phase-4",k)in reads:
                x,m=reads[t,k];z,n=reads["phase-4",k];prior_drift.append(cos(x,z));margin.append(n-m)
    # Actual final ONSET feature codebook spectrum; eventless queries are
    # excluded and the observed denominator is explicit.
    observed=[(k,v[0])for (t,k),v in reads.items()if t=="phase-4"]
    if observed:
        X=np.stack([v for _,v in observed]);U=X/np.linalg.norm(X,axis=1,keepdims=True)
        G=U@U.T;ev=np.linalg.eigvalsh(G);participation=float(np.trace(G)**2/np.sum(G*G))
        rank=int(np.count_nonzero(ev>max(float(ev[-1])*1e-8,1e-10)))
        i,j=np.triu_indices(len(observed),1);cue=np.array([int(k.split("-")[2])for k,_ in observed]);cross=G[i[cue[i]!=cue[j]],j[cue[i]!=cue[j]]]
        spectrum=dict(observed_eventful=len(observed),effective_rank=participation,numerical_rank_relative_1e_8=rank,max_eigenvalue=float(ev[-1]),cross_cue_pairs=len(cross),cross_cue_abs_cosine_mean=float(np.mean(np.abs(cross)))if len(cross)else None)
    else:spectrum=dict(observed_eventful=0,effective_rank=None)
    mean=lambda v:float(np.mean(v))if v else None
    return dict(first_four_matched_sha=h.hexdigest(),future_diagnostics=future,phase_physiology={k:dict(v)for k,v in phase_stats.items()},final_physiology=dict(stats),final_reads=final,actual_read_geometry=dict(spectrum=spectrum,final_same_cue_pairs=len(pair),final_mean_cosine=mean(pair),earlier_live_matched=len(prior_drift),earlier_live_cosine=mean(prior_drift),earlier_live_rival_margin_change=mean(margin)),rss_kib=terminal["rss_kib"],wall_s=terminal["wall_s"])
def main():
    p=argparse.ArgumentParser();p.add_argument("evidence",type=Path);p.add_argument("raw_root",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    idx={}
    for path in a.evidence.glob("*.audit.json"):
        r=json.loads(path.read_text());req(r['status']=="INDEPENDENT_Y24_Q8_AUDIT_PASS","all independent audits");idx[r["seed"],r["regime"]]=r
    req(set(idx)=={(s,m)for s in SEEDS for m in MODES},"complete prospective six-owner inventory")
    arms={};info={}
    for s in SEEDS:req(len({idx[s,m]["initial_anchor"]for m in MODES})==1,"pristine matched anchors")
    for mode in MODES:
        rr=[idx[s,mode]for s in SEEDS];per={}
        for seed in SEEDS:
            files=list(a.raw_root.glob(f"y24-run*/{seed}-{mode}.jsonl"));req(len(files)==1,"actual one native owner")
            d=native(files[0]);info[seed,mode]=d
            p=idx[seed,mode]["panels"];per[str(seed)]=dict(p,original_earlier_exact=p["original_acquired_exact"]-p["phases"][-1]["new_after"],original_earlier_retained=p["original_acquired_retained"]-p["phases"][-1]["new_after"],actual_codebook=idx[seed,mode]["geometry"]["actual_codebook"],**{k:v for k,v in d.items()if k!="first_four_matched_sha"})
        phases=[{k:sum(r["panels"]["phases"][i][k]for r in rr)for k in ("prior_exact","retained","old_after","new_after","all_after","possible","complete_sets")} for i in range(4)]
        for i,p in enumerate(phases):p["phase"]=i+1;p["per_context"]=[sum(r["panels"]["phases"][i]["per_context"][j]for r in rr)for j in range(2*(i+1))]
        arms[mode]=dict(phases=phases,final_exact=sum(r["panels"]["final_exact"]for r in rr),eight_context_sets=sum(r["panels"]["eight_context_sets"]for r in rr),original_earlier_exact=sum(x["original_earlier_exact"]for x in per.values()),original_earlier_retained=sum(x["original_earlier_retained"]for x in per.values()),per_seed=per,max_abs_axis_offdiag=max(r["geometry"]["axis_max_offdiag"]for r in rr),final_unique=sum(r["geometry"]["stats"]["final_unique"]for r in rr))
    for seed in SEEDS:req(info[seed,"q8"]["first_four_matched_sha"]==info[seed,"reuse4"]["first_four_matched_sha"],"first-four actual geometry/physical/credit parity")
    rows=list(idx.values());result=dict(seed_count=2,matched_owner_count=6,first_four_Q8_reuse_exact_parity=True,train_ticks=sum(r["train_ticks"]for r in rows),eval_ticks=sum(r["eval_ticks"]for r in rows),captures=sum(r["captured_events"]for r in rows),score_vectors=sum(r["score_vectors"]for r in rows),typed_arrays=sum(r["typed_arrays"]for r in rows),raw_bytes=sum(r["raw_bytes"]for r in rows),revocation_denials=sum(r["geometry"]["stats"]["revoked_denials"]for r in rows),sibling_parity=sum(r["geometry"]["stats"]["sibling_parity"]for r in rows),future_denials=sum(r["geometry"]["stats"]["future_denials"]for r in rows),negative_denials=sum(r["geometry"]["stats"]["negative_denials"]for r in rows),arms=arms,release_permitted=False)
    with a.out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps({arm:{k:v for k,v in row.items()if k!="per_seed"}for arm,row in arms.items()},indent=2))
if __name__=="__main__":main()
