"""Independent actual W chain and complete full-vocab local margin audit."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def dec(r):
    b=base64.b64decode(r["b64"],validate=True);req(hashlib.sha256(b).hexdigest()==r["sha256"],"exact recorded array")
    return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def score(W,X):
    A=np.empty((len(X),W.shape[1]),np.float64)
    for lo in range(0,W.shape[1],4096):A[:,lo:lo+4096]=X@W.numpy()[:,lo:lo+4096].astype(np.float64)
    return A
def margins(S,y):
    i=np.arange(len(y));a=S.copy();v=a[i,y].copy();a[i,y]=-np.inf
    return v-a.max(1)
def audit(path,prefix_updates=None):
    H=hashlib.sha256();W=None;end=0;anchor=None;pending=None;latest=None;guarded={};probes={};probe_receipts={};hist={};pairs={};traces={};phase=None;chain=0;guard_count=0;floor_losses=0;native_losses=0;cross=0;max_delta=0.;source_eval_ticks=0;all_probe_kinds={};t=None;waiting_stop=None
    for l in Path(path).open("rb"):
        H.update(l);d=json.loads(l);st=d["stage"]
        if st=="relation_token_result":latest=d
        elif st=="native_pair_credit":pairs[d["pair_id"]]=d
        elif st=="relation_native_trace":traces[d["source"]]=d
        elif st=="probe_recovery":probe_receipts[d["phase"],d["source"]]=d;source_eval_ticks+=d["physical_eval_ticks"]
        elif st=="all_rival_probe":
            sid=d["source"];ph=d["phase"];r=probe_receipts[ph,sid];v=dec(d["feature"]);req(v.shape==(516,)and sid.startswith("train-")and int(sid.split("-")[1])<2*(ph-1),"actual prior source-only feature")
            pair=pairs[d["pair_id"]];req(pair["lesson_id"].split("-",2)[2]==sid and pair["actual"][0]["target_token_id"]==d["target"]and traces[sid]["row"]==d["row"]and traces[sid]["fact_status"]=="QUALIFIED","original acquired current source anchor")
            if d["kind"]=="actual_current_training_probe":req(r["status"]=="ACTUAL_EVENTFUL_TRAINING_SOURCE_READ"and r["feature"]["sha256"]==d["feature"]["sha256"]and r["authority"] is True and r["acquired_pair"]==d["pair_id"],"real source-only probe receipt")
            else:req(d["kind"]=="historical_scored_ONSET"and r["status"]=="UNAVAILABLE_ACTUAL_ONSET"and hist[sid]["feature"]["sha256"]==d["feature"]["sha256"],"actual scored historical fallback")
            probes.setdefault(ph,{})[sid]=(d,v.astype(np.float64));all_probe_kinds[d["kind"]]=all_probe_kinds.get(d["kind"],0)+1
        elif st=="projector_chain_anchor":
            req(anchor is None and d["shape"]==[516,50257]and len(probes[2])==18,"initial actual phase2 chain anchor");anchor=d;W=torch.empty(d["shape"],dtype=torch.float32)
        elif st=="full_projector_chunk":
            req(W is not None and d["left"]==end and d["right"]==min(end+4096,50257),"contiguous native W chunks")
            W[:,end:d["right"]]=torch.from_numpy(dec(d["weight"]));end=d["right"]
            if end==50257:req(sha(W.numpy())==anchor["weight_sha"] and data_sha256(W)==anchor["logical_sha"],"independent exact native W chain anchor")
        elif st=="all_rival_guard":
            req(W is not None and end==50257 and d["weight_before"]==sha(W.numpy())and pending is None and waiting_stop is None,"exact current W before actual native step");pending=d
        elif st=="margin_guard":
            sid=d["lesson_id"].split("-",2)[2];pos=int(d["role"]=="STOP");phase=(int(d["lesson_id"].split("-")[0][4:])-1)//3+1
            if pos==0:hist[sid]=d
            if phase==1:continue
            req(end==50257 and latest["source"]==sid and latest["pos"]==pos and latest["eventful"],"actual current full scored teacher")
            raw=base64.b64decode(latest["score_f32_b64"],validate=True);req(hashlib.sha256(raw).hexdigest()==latest["score_f32_sha256"],"actual score bytes")
            e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.;req(sha(e.numpy())==d["native_error_sha"],"reconstructed exact local CE")
            x=dec(d["feature"]);z=dec(d["projected"]);gain=d["gain"];wb=sha(W.numpy())
            req(wb==d["teacher_w_before"],"original teacher W before")
            if pos==0:
                g=pending;req(g is not None and g["lesson_id"]==d["lesson_id"] and g["phase"]==phase and len(probes[phase])==18*(phase-1),"same actual all-rival observer")
                rr=g["records"];keys=sorted(probes[phase]);req([r["source"]for r in rr]==keys,"exact all prior source inventory")
                X=np.stack([probes[phase][k][1]for k in keys]);y=np.array([probes[phase][k][0]["target"]for k in keys]);S=score(W,X);m=margins(S,y);f=np.clip(m,0.,.05);positive=m>0
                req(sha(S)==g["score_before_sha"],"exact current full-vocab before score receipt")
                native=margins(S+gain*np.outer(X@x.astype(np.float64),e.numpy().astype(np.float64)),y);pred=margins(S+gain*np.outer(X@z.astype(np.float64),e.numpy().astype(np.float64)),y)
                req(np.max(np.abs(m-[r["before"]for r in rr]))<1e-10 and np.max(np.abs(native-[r["stock"]for r in rr]))<1e-10 and np.max(np.abs(pred-[r["predicted"]for r in rr]))<1e-10,"independent direct all-rival arithmetic")
                req(float(np.linalg.norm(z.astype(np.float64)))<=float(np.linalg.norm(x.astype(np.float64)))+2e-6,"bounded original update norm")
                for i,k in enumerate(keys):
                    r=rr[i];p=probes[phase][k][0];req(r["feature_sha"]==p["feature"]["sha256"]and r["target"]==p["target"]and r["row"]==p["row"]and r["eligible"]==bool(positive[i]),"actual prior probe identity")
                    if positive[i]:
                        c=gain*(float(e[y[i]])-e.numpy().astype(np.float64));bound=f[i]-(S[i,y[i]]-S[i]) # direct signed inequalities independent of slab module
                        lo=max(bound[c>0]/c[c>0])if (c>0).any()else None;hi=min(bound[c<0]/c[c<0])if (c<0).any()else None
                        req((lo is None and r["lower"] is None or lo is not None and abs(min(0.,lo)-r["lower"])<1e-9)and(hi is None and r["upper"]is None or hi is not None and abs(max(0.,hi)-r["upper"])<1e-9),"independent all-vocab slab bounds")
                tm=g["trust_math"];dot=float(x.astype(np.float64)@z.astype(np.float64))
                req(abs(dot-g["actual_current_dot"])<1e-10 and tm["best_dot"]>=tm["base_dot"]-1e-12 and tm["norm"]<=tm["radius"]+1e-8 and tm["candidate_count"]<=30,"actual trust norm/dot receipts")
                if g["policy"]=="trust":
                    req(np.all(pred[positive]>=f[positive]-2e-5)and dot>=tm["base_dot"]-2e-5 and abs(dot-tm["best_dot"])<2e-5,"independent actual current-dot and old floor")
                else:
                    req(g["policy"]=="trust_dose" and np.max(np.abs(z.astype(np.float64)-x.astype(np.float64)*(tm["norm"]/tm["radius"])))<2e-6,"exact same trust norm direction control")
            # Independently apply the exact original native FP32 multiply-add.
            zt=torch.from_numpy(z);tile=max(1,(4<<20)//(4*W.shape[1]))
            for lo in range(0,W.shape[0],tile):W[lo:lo+tile].add_(torch.outer(zt[lo:lo+tile],e),alpha=gain)
            after=sha(W.numpy());chain+=1
            if pos==0:
                req(after==g["weight_after"],"exact native weight update chain")
                A=score(W,X);a=margins(A,y);req(sha(A)==g["score_after_sha"]and np.max(np.abs(a-[r["after"]for r in rr]))<1e-10,"independent actual full-vocab after scores")
                loss=int(np.sum((a<f-3e-5)&positive));crossings=int(np.sum((a<=0)&positive));req(loss==g["active_floor_losses"]and crossings==g["positive_margin_crossings"],"actual independent margin floor and loss census")
                if g["policy"]=="trust":req(loss==0,"actual independent represented floor")
                floor_losses+=loss;cross+=crossings;native_losses+=int(np.sum((native<f-3e-5)&positive));max_delta=max(max_delta,float(np.max(np.abs(a-pred))));guard_count+=1;pending=None
            else:waiting_stop=(d["lesson_id"],wb,after)
        elif st=="projector_chain":
            req(waiting_stop==(d["lesson_id"],d["before"],d["after"])and d["role"]=="STOP","exact unmodified prior STOP guard and W chain");waiting_stop=None
        elif st=="terminal":t=d
        if prefix_updates is not None and chain>=prefix_updates and pending is None and waiting_stop is None:
            return dict(status="INDEPENDENT_Y78_PREFIX_ONLY",raw_prefix_sha256=H.hexdigest(),chain_updates=chain,guarded_ONSET=guard_count,native_predicted_floor_losses=native_losses,actual_floor_losses=floor_losses,actual_positive_margin_crossings=cross,rounding_max_delta=max_delta,source_probe_kinds=all_probe_kinds,source_eval_ticks=source_eval_ticks,execution_permitted=False)
    req(t and t["status"]=="COMPLETE"and end==50257 and pending is None and waiting_stop is None and chain>0 and guard_count>0 and sum(map(len,probes.values()))==108,"complete actual chain, source panels and terminal")
    return dict(status="INDEPENDENT_Y78_FULL_CHAIN_PASS",arm=t["arm"],seed=t["seed"],raw_sha256=H.hexdigest(),chain_updates=chain,guarded_ONSET=guard_count,native_predicted_floor_losses=native_losses,actual_floor_losses=floor_losses,actual_positive_margin_crossings=cross,rounding_max_delta=max_delta,source_probe_kinds=all_probe_kinds,source_eval_ticks=source_eval_ticks,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);p.add_argument("--prefix-updates",type=int);a=p.parse_args();torch.set_num_threads(1);r=audit(a.raw,a.prefix_updates)
    with a.out.open("x")as f:json.dump(r,f,sort_keys=True,indent=2);f.write("\n")
    print(json.dumps(r,sort_keys=True))
if __name__=="__main__":main()
