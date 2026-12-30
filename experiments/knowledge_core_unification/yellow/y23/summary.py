"""Aggregate complete Y23 owners, A parity, and separate regression/new seeds."""
import argparse,hashlib,json,base64
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
ARMS=("base","rival","dose","sham")
SEEDS=(3233,3277,3299)
def req(v,m):
    if not v:raise RuntimeError(m)
def canon(r):return json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def physical(raw):
    a=hashlib.sha256();b=hashlib.sha256();cases={};pre={};fail=[];phase=0;reads={};targets=set();phys=Counter();per_read={}
    with raw.open()as f:
        for l in f:
            r=json.loads(l);s=r["stage"]
            if s=="start":
                cases={d["key"]:d for d in r["cases"]};targets={d["response_ids"][0]for d in cases.values()if d["split"]=="train"}
            elif s=="wave_anchor":
                if r["wave"]<=3:a.update(canon({k:r[k]for k in ("wave","bank","sidecar","fact_counts","index_counts")}))
                phase=r["wave"]//3
            elif s in ("writer","relation_token_result","relation_ca3_write","ca3_write")and phase==0:a.update(canon(r))
            elif s=="panel":
                if r["tag"] in ("post-A","post-B") and r["key"].startswith(("held-0-","held-1-")) and r["ranks"] and r["ranks"][0]["eventful"]:
                    rank=r["ranks"][0];matches=[]
                    for ev in r["events"]:
                        if ev["stage"]=="decoder_component" and ev["pos"]==0:
                            a0=ev["read"];raw0=base64.b64decode(a0["b64"],validate=True)
                            req(hashlib.sha256(raw0).hexdigest()==a0["sha256"],"actual read bytes")
                            z=np.frombuffer(raw0,dtype=np.float32).copy().reshape(a0["shape"])
                            if data_sha256(torch.from_numpy(z))==rank["feature_sha256"]:matches.append(z.astype(np.float64))
                    req(matches,"actual observed held read feature")
                    rawv=base64.b64decode(rank["score_f32_b64"],validate=True);req(hashlib.sha256(rawv).hexdigest()==rank["score_f32_sha256"],"actual full held score")
                    v=np.frombuffer(rawv,dtype=np.float32);y=rank["target"];margin=float(v[y])-max(float(v[j])for j in targets if j!=y)
                    reads[r["tag"],r["key"]]=(matches[0],margin)
                if r["tag"]=="post-A":
                    pre[r["key"]]=r["exact"];a.update(canon({k:r[k]for k in ("key","exact","actual","ranks","events","receipts","sidecar_after")}))
                if r["tag"]=="post-B":
                    is_A=r["key"].startswith(("held-0-","held-1-"));phase_key="A"if is_A else"B"
                    onset_eventful=bool(r["ranks"]and r["ranks"][0]["eventful"])
                    phys[phase_key+"_onset_eventful"]+=int(onset_eventful)
                    phys[phase_key+"_onset_eventless"]+=int(not onset_eventful)
                    phys[phase_key+"_any_eventless"]+=int(r["actual"]["eventless_decisions"]>0)
                    phys[phase_key+"_learned_EOS"]+=int(r["actual"]["learned_eos"])
                    phys[phase_key+"_first_correct"]+=int(bool(r["actual"]["decision_ids"]and r["actual"]["decision_ids"][0]==cases[r["key"]]["response_ids"][0]))
                    selected=any(e["stage"]=="relation_selected"and e["authority"]for e in r["scoped"])
                    unique=any(e["stage"]=="relation_apical"and e["pos"]==0 and e["trace_status"]=="unique"for e in r["scoped"])
                    phys[phase_key+"_silent_with_unique_trace"]+=int(not onset_eventful and selected and unique)
                    counts=[]
                    for ev in r["events"]:
                        if ev["stage"]!="physical":continue
                        if not ev["prep"] and ev["position"]!=0:continue
                        a0=ev["spikes"];raw0=base64.b64decode(a0["b64"],validate=True)
                        req(hashlib.sha256(raw0).hexdigest()==a0["sha256"],"actual zone spike receipt")
                        counts.append((ev["prep"],int(np.count_nonzero(np.frombuffer(raw0,dtype=np.dtype(a0["dtype"]))))))
                    per_read[r["key"]]=dict(onset_eventful=onset_eventful,eventless_decisions=r["actual"]["eventless_decisions"],physical_ticks=r["actual"]["physical_ticks"],source_selected=selected,onset_unique_trace=unique,preparation_nonzero_zone_spikes=sum(v for prep,v in counts if prep),onset_nonzero_zone_spikes=sum(v for prep,v in counts if not prep))
                    b.update(canon({k:r[k]for k in ("key","exact","actual","ranks","events","receipts","sidecar_after")}))
                    if not r["exact"]:
                        q=r["ranks"][0]if r["ranks"]else None
                        fail.append(dict(key=r["key"],target=cases[r["key"]]["response"],actual=r["actual"]["observed_output"],pre_exact=pre[r["key"]],rank=q["rank"]if q else None,margin_EOS=q["target_eos_margin"]if q else None,learned_EOS=r["actual"]["learned_eos"]))
    changes=[]
    for (tag,k),(x,m)in reads.items():
        if tag=="post-A"and ("post-B",k)in reads:
            z,n=reads["post-B",k];changes.append(dict(key=k,cosine=float(x@z/(np.linalg.norm(x)*np.linalg.norm(z))),rival_margin_delta=n-m))
    return dict(A_physical_sha=a.hexdigest(),B_physical_sha=b.hexdigest(),failures=fail,final_physiology=dict(phys),final_per_read=per_read,live_A_matched=len(changes),live_A_mean_cosine=float(np.mean([q["cosine"]for q in changes]))if changes else None,live_A_mean_rival_margin_delta=float(np.mean([q["rival_margin_delta"]for q in changes]))if changes else None,live_A_changes=changes)
def summarize(evidence,root,prior):
    idx={}
    for p in evidence.glob("*.audit.json"):
        r=json.loads(p.read_text());req(r["status"]=="INDEPENDENT_Y23_RIVAL_AUDIT_PASS","all independent audits");idx[r["seed"],r["regime"]]=r
    req(set(idx)=={(s,m)for s in SEEDS for m in ARMS},"prespecified complete owners")
    info={}
    for s in SEEDS:
        req(len({idx[s,m]["initial_anchor"]for m in ARMS})==1,"pristine owner parity")
        for m in ARMS:
            files=list(root.glob(f"y23-run*/{s}-{m}.jsonl"));req(len(files)==1,"one actual complete raw owner")
            info[s,m]=physical(files[0])
        req(len({info[s,m]["A_physical_sha"]for m in ARMS})==1,"A equal actual physical/credit/read receipts")
    prior_info=physical(prior);req(info[3233,"base"]["A_physical_sha"]==prior_info["A_physical_sha"] and info[3233,"base"]["B_physical_sha"]==prior_info["B_physical_sha"],"known targeted base exact Y22 physical parity")
    def group(seeds):
        result={}
        for m in ARMS:
            r=[idx[s,m]for s in seeds]
            result[m]=dict(totals={k:sum(q["panels"][k]for q in r)for k in r[0]["panels"]},per_seed={str(s):dict(idx[s,m]["panels"],credit=idx[s,m]["credit"],failure_observations=info[s,m]["failures"],final_physiology=info[s,m]["final_physiology"],final_per_read=info[s,m]["final_per_read"],live_A_geometry={k:v for k,v in info[s,m].items()if k.startswith("live_A")})for s in seeds},true_margin_stats={k:sum(q["credit"]["true_margin_stats"][k]for q in r)for k in r[0]["credit"]["true_margin_stats"]},positive_constraints=sum(q["credit"]["positive_constraints"]for q in r),compressed_constraints=sum(q["credit"]["compressed_constraints"]for q in r),mean_candidate_ratio=float(np.mean([q["credit"]["mean_candidate_ratio"]for q in r])),min_candidate_ratio=min(q["credit"]["min_candidate_ratio"]for q in r))
        return result
    rows=list(idx.values());return dict(fresh=group(SEEDS[1:]),regression=group(SEEDS[:1]),native_attempts=len(rows),seed_count=3,A_exact_parity=True,targeted_base_Y22_A_B_parity=True,train_ticks=sum(r["train_ticks"]for r in rows),eval_ticks=sum(r["eval_ticks"]for r in rows),captures=sum(r["captured_events"]for r in rows),score_vectors=sum(r["score_vectors"]for r in rows),typed_arrays=sum(r["typed_arrays"]for r in rows),raw_bytes=sum(r["raw_bytes"]for r in rows),revocation_denials=sum(r["geometry"]["stats"]["revoked_denials"]for r in rows),sibling_parity=sum(r["geometry"]["stats"]["sibling_parity"]for r in rows),max_old_margin_reconstruction_error=max(r["credit"]["max_old_margin_reconstruction_error"]for r in rows),max_direction_error=max(r["credit"]["max_direction_error"]for r in rows),release_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("evidence",type=Path);p.add_argument("raw_root",type=Path);p.add_argument("--prior",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    result=summarize(a.evidence,a.raw_root,a.prior)
    with a.out.open("x")as f:json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print(json.dumps({tag:{m:r["totals"]for m,r in result[tag].items()}for tag in ("regression","fresh")},indent=2))
if __name__=="__main__":main()
