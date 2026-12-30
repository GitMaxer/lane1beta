#!/usr/bin/env python3
"""Detached exact archived pre/pristine scale comparison; no native owner/W reconstruction."""
import argparse,base64,collections,hashlib,json,gzip,math
from pathlib import Path
import numpy as np
ARMS=("stock","key_only","source_cue","common_cue_sham")
EOS=50256
def req(v,m):
    if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def unpack(t):
    if t is None:return None
    b=base64.b64decode(t["b64"],validate=True)
    req(sha(b)==t["sha256"],"actual tensor SHA")
    a=np.frombuffer(b,dtype=np.dtype(t["dtype"]))
    req(a.size==math.prod(t["shape"]) and np.isfinite(a).all(),"actual finite raw tensor")
    return a.reshape(t["shape"])
def score(q):
    b=base64.b64decode(q["score_f32_b64"],validate=True)
    req(sha(b)==q["score_f32_sha256"]and len(b)==50257*4,"actual full FP32 score bytes")
    a=np.frombuffer(b,dtype="<f4")
    req(np.isfinite(a).all()and q["eventful"]and int(a.argmax())==q["winner"],"actual full score winner")
    return a.copy()
def mean_or_none(xs):return float(np.mean(xs))if xs else None
def median_or_none(xs):return float(np.median(xs))if xs else None
def cosine(x,y):
    a=x.astype(np.float64).reshape(-1);b=y.astype(np.float64).reshape(-1)
    req(a.shape==b.shape,"actual comparable tensor shape")
    d=np.linalg.norm(a)*np.linalg.norm(b)
    return float((a@b)/d)if d else None
def H(x):return x["sha256"]if x else None
def panel(r):
    ev=r["events"];phy=[x for x in ev if x["stage"]=="physical"]
    req(len(phy)==r["actual"]["physical_ticks"]and (not phy or all(y["tick"]==x["tick"]+1 for x,y in zip(phy,phy[1:]))),"actual consecutive physical frames")
    first=r["ranks"][0]if r["ranks"]else None
    req(first and first["eventful"],"archive actual pre first decision eventful")
    scores=score(first);target=r["expected"][0]
    req(first["target"]==target,"actual pristine target observation")
    target_margin=float(scores[target]-np.max(np.concatenate([scores[:target],scores[target+1:]])))
    win=int(first["winner"]);winner_margin=float(scores[win]-np.max(np.concatenate([scores[:win],scores[win+1:]])))
    target_eos_margin=float(scores[target]-scores[EOS])
    rank=int(np.count_nonzero(scores>scores[target]))+1
    raw=next(x for x in ev if x["stage"]=="raw_query")
    ca=next(x for x in ev if x["stage"]=="ca3_cleanup")
    sel=next(x for x in ev if x["stage"]=="selected_query")
    comp=next(x for x in ev if x["stage"]=="decoder_component"and x["pos"]==0)
    frames=[]
    for p in phy:
        sp=unpack(p["spikes"]);mesh=unpack(p["mesh"]);inp=unpack(p["input"])
        req(sp is not None and mesh is not None and inp is not None and np.isfinite(sp).all()and np.isfinite(mesh).all(),"actual native frame tensors")
        frames.append(dict(tick=p["tick"],prep=bool(p["prep"]),position=p["position"],active=p["active"],spike_shape=list(sp.shape),mesh_shape=list(mesh.shape),input_shape=list(inp.shape),
                           spike_hash=H(p["spikes"]),mesh_hash=H(p["mesh"]),input_hash=H(p["input"]),
                           spike_positive=int(np.count_nonzero(sp>0)),spike_sum=float(sp.astype(np.float64).sum()),spike_elements=sp.size,
                           mesh_mean=float(mesh.astype(np.float64).mean()),mesh_positive_fraction=float(np.count_nonzero(mesh>0)/mesh.size)))
    def phys_summary(fs):
        cells=sum(x["spike_elements"]for x in fs)
        return dict(frames=len(fs),spike_positive=sum(x["spike_positive"]for x in fs),spike_sum=sum(x["spike_sum"]for x in fs),cell_ticks=cells,
                    spike_positive_fraction=sum(x["spike_positive"]for x in fs)/cells if cells else None,
                    spike_sum_per_cell_tick=sum(x["spike_sum"]for x in fs)/cells if cells else None,
                    mesh_mean=mean_or_none([x["mesh_mean"]for x in fs]),mesh_positive_fraction=mean_or_none([x["mesh_positive_fraction"]for x in fs]))
    return dict(key=r["key"],target=target,exact=r["exact"],winner=win,decision_ids=r["actual"]["decision_ids"],learned_eos=r["actual"]["learned_eos"],target_margin=target_margin,target_eos_margin=target_eos_margin,target_rank=rank,winner_margin=winner_margin,
                raw_query=H(raw["vector"]),actual_ca3_q=H(ca["q"]),ca3_sdr=H(ca["sdr"]),cleanup_pole=H(ca["pole"]),selected_q=H(sel["q"]),first_presented=H(comp["presented"]),first_read=H(comp["read"]),
                first_score=first["score_f32_sha256"],read_array=unpack(comp["read"]),score_array=scores,owner=r["owner_after"],W=r["W_after"],frames=frames,
                all_frames=phys_summary(frames),first_position=phys_summary([x for x in frames if x["position"]==0 and not x["prep"]]),
                preparation=phys_summary([x for x in frames if x["prep"]]),first_decision_EOS=win==EOS)
def read_archive(path):
    op=gzip.open if path.suffix==".gz"else open;h=hashlib.sha256();start=None;terminal=None;pre={};first_writer=collections.defaultdict(list);last_writer={};first_credit={};first_query={};post_W=collections.defaultdict(set)
    with op(path,"rb")as f:
        for l in f:
            if not l.strip():continue
            h.update(l);r=json.loads(l);st=r["stage"];arm=r.get("arm")
            if st=="start":start=r
            elif st=="terminal":terminal=r
            elif st=="panel"and r["tag"]=="pre":pre[(arm,r["key"])]=panel(r)
            elif st=="panel"and r["tag"]=="post":post_W[arm].add(r["W_after"])
            elif st=="writer":
                q=r["receipt"];last_writer[arm]=q
                if len(first_writer[arm])<2:first_writer[arm].append(q)
            elif st=="native_pair_credit"and arm not in first_credit:first_credit[arm]=r
            elif st=="train_query"and arm not in first_query:
                p=[e for e in r["events"]if e["stage"]=="physical"]
                first_query[arm]=dict(key=r["key"],q=H(r["q"]),q_raw=H(r["q_raw"]),poles=[H(z)for z in r["poles"]],indices=r["indices"],physical_ticks=len(p),
                                      physical_input_hashes=[H(z["input"])for z in p],raster_shapes=[z["spikes"]["shape"]for z in p],Mesh_shapes=[z["mesh"]["shape"]for z in p])
    req(start and terminal and terminal["status"]=="COMPLETE"and len(pre)==128,"complete archive and 128 pristine reads")
    req(all(r["owner"]==start["owner"]and r["W"]==start["W"]for r in pre.values()),"actual pre owner/W pristine for every source")
    req(set(post_W)==set(ARMS)and all(len(s)==1 for s in post_W.values()),"exact one final observed W hash per arm")
    return dict(start=start,terminal=terminal,pre=pre,first_writer=dict(first_writer),last_writer=last_writer,first_credit=first_credit,first_query=first_query,
                post_W={arm:next(iter(s))for arm,s in post_W.items()},raw_sha=h.hexdigest())
def compare(base,scale):
    a=read_archive(base);b=read_archive(scale)
    sa,sb=a["start"],b["start"]
    req(sa["seed"]==sb["seed"]==4057 and sa["cases"]==sb["cases"]and sa["source_witnesses"]==sb["source_witnesses"],"exact frozen source/teacher/witness")
    req(sa["W"]==sb["W"]and sa["owner"]!=sb["owner"]and sb["scale_layout"]["width"]==512,"identical actual initial W, different actual native owner shape")
    req(set(a["pre"])==set(b["pre"]),"paired actual pristine source inventory")
    rs={};ag={}
    fields=("raw_query","actual_ca3_q","ca3_sdr","cleanup_pole","selected_q","first_presented","first_read","first_score")
    for arm in ARMS:
        rr=[]
        for k in a["pre"]:
            if k[0]!=arm:continue
            x,y=a["pre"][k],b["pre"][k]
            req(x["target"]==y["target"]and not x["exact"]and not y["exact"],"actual known pristine incorrect target")
            same={f:x[f] is not None and x[f]==y[f]for f in fields}
            xx,yy=x["score_array"],y["score_array"];d=yy.astype(np.float64)-xx
            xp,yp=x["frames"],y["frames"];pairs=list(zip(xp,yp))
            r=dict(key=k[1],target=x["target"],same_hash=same,winner_base=x["winner"],winner_scale=y["winner"],winner_equal=x["winner"]==y["winner"],
                   first_EOS_base=x["first_decision_EOS"],first_EOS_scale=y["first_decision_EOS"],decisions_base=x["decision_ids"],decisions_scale=y["decision_ids"],
                   target_margin_base=x["target_margin"],target_margin_scale=y["target_margin"],target_margin_delta=y["target_margin"]-x["target_margin"],
                   target_EOS_margin_base=x["target_eos_margin"],target_EOS_margin_scale=y["target_eos_margin"],target_rank_base=x["target_rank"],target_rank_scale=y["target_rank"],
                   winner_margin_base=x["winner_margin"],winner_margin_scale=y["winner_margin"],
                   first_read_cosine=cosine(x["read_array"],y["read_array"]),score_cosine=cosine(xx,yy),score_difference_L2=float(np.linalg.norm(d)),score_difference_max_abs=float(np.max(np.abs(d))),
                   aligned_physical_frames=len(pairs),aligned_same_input=sum(p["input_hash"]==q["input_hash"]for p,q in pairs),aligned_same_active_zones=sum(p["active"]==q["active"]for p,q in pairs),
                   aligned_same_mesh_shape=sum(p["mesh_shape"]==q["mesh_shape"]for p,q in pairs),aligned_same_mesh_hash=sum(p["mesh_hash"]==q["mesh_hash"]for p,q in pairs),
                   aligned_same_spike_shape=sum(p["spike_shape"]==q["spike_shape"]for p,q in pairs),aligned_same_spike_hash=sum(p["spike_hash"]==q["spike_hash"]for p,q in pairs),
                   physical_frames_base=xp,physical_frames_scale=yp,
                   all_frames_base=x["all_frames"],all_frames_scale=y["all_frames"],first_position_base=x["first_position"],first_position_scale=y["first_position"],
                   preparation_base=x["preparation"],preparation_scale=y["preparation"],
                   shapes_base=sorted({str(p["spike_shape"])+str(p["mesh_shape"])for p in xp}),shapes_scale=sorted({str(p["spike_shape"])+str(p["mesh_shape"])for p in yp}))
            rr.append(r)
        req(len(rr)==32,"32 paired pristine cases per arm")
        rs[arm]=rr
        def pooled_activity(side,kind):
            p=[z[f"{kind}_{side}"]for z in rr];cts=sum(x["cell_ticks"]for x in p)
            return dict(frames=sum(x["frames"]for x in p),spike_positive=sum(x["spike_positive"]for x in p),cell_ticks=cts,
                        spike_positive_fraction=sum(x["spike_positive"]for x in p)/cts if cts else None,
                        spike_sum_per_cell_tick=sum(x["spike_sum"]for x in p)/cts if cts else None,
                        mean_case_mesh_activity=mean_or_none([x["mesh_mean"]for x in p if x["mesh_mean"]is not None]))
        ag[arm]=dict(n=len(rr),same_hash={f:sum(r["same_hash"][f]for r in rr)for f in fields},
                     same_first_winner=sum(r["winner_equal"]for r in rr),winner_EOS_base=sum(r["first_EOS_base"]for r in rr),winner_EOS_scale=sum(r["first_EOS_scale"]for r in rr),
                     same_total_ticks=sum(r["all_frames_base"]["frames"]==r["all_frames_scale"]["frames"]for r in rr),same_first_position_ticks=sum(r["first_position_base"]["frames"]==r["first_position_scale"]["frames"]for r in rr),
                     median_target_margin_base=median_or_none([r["target_margin_base"]for r in rr]),median_target_margin_scale=median_or_none([r["target_margin_scale"]for r in rr]),
                     median_paired_target_margin_delta=median_or_none([r["target_margin_delta"]for r in rr]),median_target_EOS_margin_base=median_or_none([r["target_EOS_margin_base"]for r in rr]),median_target_EOS_margin_scale=median_or_none([r["target_EOS_margin_scale"]for r in rr]),
                     median_winner_margin_base=median_or_none([r["winner_margin_base"]for r in rr]),median_winner_margin_scale=median_or_none([r["winner_margin_scale"]for r in rr]),
                     median_first_read_cosine=median_or_none([r["first_read_cosine"]for r in rr if r["first_read_cosine"]is not None]),
                     median_score_cosine=median_or_none([r["score_cosine"]for r in rr if r["score_cosine"]is not None]),
                     median_score_difference_L2=median_or_none([r["score_difference_L2"]for r in rr]),
                     aligned_physical_frames=sum(r["aligned_physical_frames"]for r in rr),aligned_same_input=sum(r["aligned_same_input"]for r in rr),aligned_same_active_zones=sum(r["aligned_same_active_zones"]for r in rr),
                     aligned_same_mesh_shape=sum(r["aligned_same_mesh_shape"]for r in rr),aligned_same_mesh_hash=sum(r["aligned_same_mesh_hash"]for r in rr),
                     aligned_same_spike_shape=sum(r["aligned_same_spike_shape"]for r in rr),aligned_same_spike_hash=sum(r["aligned_same_spike_hash"]for r in rr),
                     activity={kind:{side:pooled_activity(side,kind)for side in ("base","scale")}for kind in ("all_frames","first_position","preparation")})
    first={}
    for arm in ARMS:
        u,v=a["first_writer"][arm],b["first_writer"][arm]
        req(len(u)==len(v)==2 and all(x["lesson_id"]==y["lesson_id"]and x["position"]==y["position"]and x["target"]==y["target"]for x,y in zip(u,v)),"same first actual teacher and writer positions")
        ca,cb=a["first_credit"][arm],b["first_credit"][arm]
        req(ca["lesson_id"]==cb["lesson_id"]and ca["pair_id"]==cb["pair_id"],"same first actual native credit pair")
        qx,qy=a["first_query"][arm],b["first_query"][arm]
        req(qx["key"]==qy["key"],"same actual first native teacher query")
        first[arm]=dict(first_query_base=qx,first_query_scale=qy,first_credit_base=ca["actual"],first_credit_scale=cb["actual"],
                        first_writer_base=u,first_writer_scale=v,
                        first_W_before_equal=u[0]["w_before"]==v[0]["w_before"],first_W_after_equal=u[0]["w_after"]==v[0]["w_after"],
                        first_mesh_direction_equal=u[0]["direction_sha"]==v[0]["direction_sha"],
                        final_observed_W_base=a["post_W"][arm],final_observed_W_scale=b["post_W"][arm],final_observed_W_equal=a["post_W"][arm]==b["post_W"][arm],
                        final_writer_W_after_base=a["last_writer"][arm]["w_after"],final_writer_W_after_scale=b["last_writer"][arm]["w_after"],
                        actual_total_W_path_base=a["terminal"]["arms"][arm]["total_W_path"],actual_total_W_path_scale=b["terminal"]["arms"][arm]["total_W_path"])
    return dict(seed=4057,base_raw_sha=a["raw_sha"],scale_raw_sha=b["raw_sha"],actual_initial_W_equal=True,actual_initial_W=sa["W"],base_owner=sa["owner"],scale_owner=sb["owner"],
                actual_pre_source_teacher_BPE_and_witness_equal=True,pristine_paired_cases=128,aggregates=ag,casewise=rs,first_training_and_final_W=first,
                limits="Archived actual raw receipts only. Initial W SHA equality and actual score/read differences are observed, no W matrix reconstructed. Training first credit predictions and losses available; full teacher training logits absent and not reconstructed. Shape change includes different physical population and initialized mesh encoder; cannot isolate a unique micro-mechanism.")
def main():
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("scale",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=compare(a.base,a.scale)
    with a.out.open("x")as f:json.dump(res,f,sort_keys=True,allow_nan=False,indent=2)
    print(json.dumps({arm:{k:v for k,v in x.items()if k in ("same_hash","same_first_winner","same_total_ticks","winner_EOS_base","winner_EOS_scale","median_first_read_cosine","median_score_cosine","median_target_margin_base","median_target_margin_scale","activity")}for arm,x in res["aggregates"].items()},indent=2))
if __name__=="__main__":main()
