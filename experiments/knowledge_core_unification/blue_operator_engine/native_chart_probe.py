"""Actual fixed-W native Flat response-geometry probe; no synthetic targets.

Run with exact HMT14 overlay ahead of checkout on PYTHONPATH and outside
checkout cwd. Every row/arm starts at the same native dynamic snapshot.
Only complete Mesh event-frame observations are accepted as response.
"""
from __future__ import annotations
import argparse
from collections import Counter
import inspect
import itertools
import json
import re
from hashlib import sha1,sha256
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
import torch.nn.functional as F

from .latent_chart import acquire_latent_chart
from .local_unitary import fit_known_blocks,role_groups
from .learn_phase import acquire,relative_error
from .phasors import pack_complex,unpack_real
from ..blue_zone_activation.benchmark import make_core
from ..blue_wave17_hypergraph.native_candidate import data_sha256,req

WIDTH=64
D=32
SLOTS=(12,12,8)
ARMS=("base","A","B","C","AB","BA")
SPLITS={"fit":48,"cal":32,"held":32}
FRESH_SEEDS=(13217,13219)
HMT14_INTEGRATED="644ca0a5cdceb30d2744518e03688272de9d9a60"
FLAT_SHA="7d4d69a8e5e44d7882ed2fc177b017af73b5f449"
ANGLE=float(np.arcsin(.22))
PROJ_SEED=1320001


def blob(path):
    b=Path(path).read_bytes()
    return sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()


def bytes_hash(a):
    x=np.ascontiguousarray(a)
    return sha256(x.tobytes()).hexdigest()


def unit(x):
    return x/max(float(np.linalg.norm(x)),1e-300)


def make_actions(seed):
    """Three distinct isometric local rotations with input-independent dose.

    T = cos(angle)I + sin(angle)J, J unitary skew-Hermitian. A is coordinate
    phase +/- angle, B/C are local complex pair rotations. All act on 32
    complex (=64 real) coordinates, actual cosine with h is cos(angle).
    """
    r=np.random.default_rng(seed+733)
    eye=np.eye(D,dtype=np.complex128)
    signs=r.choice([-1.,1.],D)
    js={"A":np.diag(1j*signs)}
    for arm in ("B","C"):
        j=np.zeros((D,D),dtype=np.complex128)
        for group in role_groups(SLOTS):
            for i,k in r.permutation(group).reshape(-1,2):
                alpha=np.exp(1j*r.uniform(-np.pi,np.pi))
                j[i,k]=alpha;j[k,i]=-np.conj(alpha)
        js[arm]=j
    t={}
    for name,j in js.items():
        np.testing.assert_allclose(j.conj().T,-j,atol=1e-14)
        np.testing.assert_allclose(j@j,-eye,atol=1e-14)
        t[name]=np.cos(ANGLE)*eye+np.sin(ANGLE)*j
    t["base"]=eye;t["AB"]=t["A"]@t["B"];t["BA"]=t["B"]@t["A"]
    return t


def source_inventory(core,seed,counts=SPLITS):
    """Disjoint actual BPE token identity inventories per split and role.

    Use canonical reversible, ASCII alphabetic single-token entries. No
    target words or labels. Each source row is an ordered tuple of 3 actual
    BPE IDs with all three role pools disjoint.
    """
    rng=np.random.default_rng(seed+991)
    pool=[]; seen_text=set()
    for i in rng.permutation(np.arange(100,50256)):
        word=core.decode_token(int(i))
        if not isinstance(word,str)or not re.fullmatch(r" ?[A-Za-z]{3,18}",word):continue
        if word.strip().lower() in seen_text or core.encode_text(word)!=[int(i)]:continue
        pool.append((int(i),word));seen_text.add(word.strip().lower())
        if len(pool)>=54:break
    req(len(pool)==54,"insufficient canonical independent BPE inventory")
    rows=[]; split_pools={}
    offset=0
    for split,n in counts.items():
        fields=[pool[offset+6*j:offset+6*(j+1)]for j in range(3)];offset+=18
        ids=[int(t)for f in fields for t,w in f]
        split_pools[split]=ids
        choices=list(itertools.product(*fields))
        selected=rng.permutation(len(choices))[:n]
        for j,index in enumerate(selected):
            tup=choices[int(index)]
            tokens=[it[0]for it in tup]
            raw=core.compute_stimulus_vec64(tokens).detach().float().cpu().contiguous().numpy().reshape(WIDTH).astype(np.float64)
            req(np.linalg.norm(raw)>1e-12 and np.isfinite(raw).all(),"invalid actual cue")
            x=unit(raw).astype(np.float32)
            rows.append({"id":f"{split}-{j:03d}","split":split,"token_ids":tokens,"token_text":[it[1]for it in tup],"input":x.tolist()})
    for i,a in enumerate(split_pools):
        for b in list(split_pools)[i+1:]:
            req(not set(split_pools[a])&set(split_pools[b]),"split BPE identity leak")
    req(len({tuple(r["token_ids"])for r in rows})==sum(counts.values()),"duplicate ordered BPE tuple")
    return rows,split_pools


def projection(input_dim,output_dim=WIDTH):
    if input_dim<output_dim:raise ValueError("fixed projection would expand observed width")
    return np.linalg.qr(np.random.default_rng(PROJ_SEED).normal(size=(input_dim,output_dim)))[0]


def array(t):
    if not isinstance(t,torch.Tensor)or t.layout!=torch.strided or t.dtype==torch.bool or t.is_complex():
        raise ValueError("actual complete dense numeric native tensor required")
    a=t.detach().cpu().contiguous().numpy().copy()
    if not np.isfinite(a).all():raise ValueError("nonfinite physical observation")
    return a


def capture_window(core,out,t0,duration):
    """Actual Mesh activity, never raw cue or router input as a response."""
    fs=tuple(getattr(out,"zone_event_frames",()))
    req(len(fs)==duration,"missing authoritative native frame")
    req(tuple(f.tick_id for f in fs)==tuple(range(t0+1,t0+duration+1)),"physical frame clock mismatch")
    mesh=[];frames=[]
    for f in fs:
        a=array(f.mesh_activity)
        source=array(f.mesh_final_source)
        spikes=array(f.spikes_by_zone)
        router=array(f.router_input)
        req(a.ndim==2 and a.shape[0]==1 and source.shape==a.shape,"missing actual Mesh output/final source")
        req(spikes.ndim==3 and spikes.shape[1]==1 and router.shape==(1,WIDTH),"incomplete tick frame")
        req(f.chemistry is not None and f.chemistry.tick_id==f.tick_id,"stale chemical snapshot")
        mesh.append(a.reshape(-1))
        frames.append({"tick":int(f.tick_id),"mesh":a.reshape(-1).tolist(),"mesh_final_source":source.reshape(-1).tolist(),
            "mesh_sha":bytes_hash(a),"router_input_sha":bytes_hash(router),"router_input":router.reshape(-1).tolist(),
            "zone_spike_counts":np.count_nonzero(spikes,axis=(1,2)).tolist(),"zone_spike_sha":bytes_hash(spikes),
            "active_zone_ids":list(f.active_zone_ids),"zone_atp_ado_load":array(f.chemistry.zone_state).tolist()})
    raw_l5=array(out.combined_l5_drive).reshape(-1)
    # This is the exact existing Flat 64D deep-layer feedback pooling,
    # NOT the authoritative temporal decoder vector. Retain raw drive too.
    pooled=F.adaptive_avg_pool1d(out.combined_l5_drive.mean(0).view(1,1,-1),WIDTH).flatten()
    l5=array(F.normalize(pooled,dim=0))
    return {"mesh_trace_full":np.concatenate(mesh).astype(np.float32).tolist(),"l5_raw":raw_l5.tolist(),
            "l5_pooled64":array(pooled).tolist(),"l5_native64":l5.tolist(),"frames":frames,
            "eventful_ticks":sum(int(np.any(np.asarray(f["mesh_final_source"])>=0))for f in frames),
            "zone_spikes_total":sum(sum(f["zone_spike_counts"])for f in frames)}


def weight_tensors(snapshot):
    """Audit named terminal W/weight and learned gain fields, not every state."""
    out={}
    def rec(v,path=()):
        if isinstance(v,dict):
            for k,a in v.items():rec(a,path+(k,))
        elif isinstance(v,(list,tuple)):
            for i,a in enumerate(v):rec(a,path+(i,))
        elif isinstance(v,torch.Tensor):
            k=path[-1]
            if isinstance(k,str)and(k.lower().startswith("w_")or k.lower()in {"w","weight","weights","ip_gain","homeostatic_expert_theta","b_out","bias"}):
                out[path]=v
    rec(snapshot)
    return out


def weight_changes(ref,current):
    c=weight_tensors(current)
    diff=[]
    for p in set(ref)|set(c):
        if p not in ref or p not in c:
            diff.append(list(p));continue
        a,b=ref[p],c[p]
        if a.shape!=b.shape or a.dtype!=b.dtype or not torch.equal(a.detach().reshape(-1).contiguous().view(torch.uint8),b.detach().reshape(-1).contiguous().view(torch.uint8)):
            diff.append(list(p))
    return diff


def rank_audit(mat):
    x=np.asarray(mat)
    s=np.linalg.svd(x,compute_uv=False)
    top=float(s[0])if len(s)else 0.
    rank=int(np.count_nonzero(s>max(1e-10,top*1e-7)))
    return {"shape":list(x.shape),"rank_rel_1e7":rank,"singular_values":s.tolist(),
        "min_max_ratio":float(s[-1]/top)if top else 0.,
        "zero_rows":int(np.count_nonzero(np.linalg.norm(x,axis=1)<=1e-12)),
        "unique_bitwise_rows":len({bytes_hash(np.asarray(r))for r in x})}


def rel(actual,pred):return relative_error(actual,pred)


def procrustes_unqualified(x,y):
    # This diagnostic returns the minimum-loss fit even at rank deficiency;
    # rank and CAL explicitly govern qualification elsewhere.
    u,s,vh=np.linalg.svd(x.conj().T@y,full_matrices=False)
    return u@vh,s


def contrast_error(target,pred,fit_mean):
    return float(np.linalg.norm(target-pred)/max(np.linalg.norm(target-fit_mean),1e-12))


def response_eval(rows,records,transforms,kind):
    """Fit on actual FIT response pairs, qualify CAL, score HELD observations."""
    idx={s:[j for j,r in enumerate(rows)if r["split"]==s]for s in SPLITS}
    mats={a:np.asarray([records[r["id"]][a][kind]for r in rows],dtype=float)for a in ARMS}
    z={a:unpack_real(m)for a,m in mats.items()}
    audits={a:{s:rank_audit(z[a][ids])for s,ids in idx.items()}for a in ARMS}
    audits_real={a:{s:rank_audit(mats[a][ids])for s,ids in idx.items()}for a in ARMS}
    gram={a:{s:rel(mats["base"][ids]@mats["base"][ids].T,mats[a][ids]@mats[a][ids].T)for s,ids in idx.items()}for a in ARMS[1:]}
    # Common-mode audit: source contrast, not merely raw response amplitude.
    # Means fitted on FIT only; HELD used exclusively for evaluation.
    means={a:mats[a][idx["fit"]].mean(axis=0)for a in ARMS}
    centered={a:mats[a]-means[a]for a in ARMS}
    centered_z={a:unpack_real(v)for a,v in centered.items()}
    contrast_rank={a:{split:rank_audit(centered_z[a][ids])for split,ids in idx.items()}for a in ARMS}
    contrast_gram={a:{split:rel(centered["base"][ids]@centered["base"][ids].T,centered[a][ids]@centered[a][ids].T)for split,ids in idx.items()}for a in ARMS[1:]}
    contrast_fraction={a:{split:float(np.linalg.norm(centered[a][ids])/max(np.linalg.norm(mats[a][ids]),1e-300))for split,ids in idx.items()}for a in ARMS}
    # True physical response AB/BA separation, not a supplied composite law.
    h=idx["held"];f=idx["fit"];c=idx["cal"]
    truth_ab=mats["AB"][h];truth_ba=mats["BA"][h]
    separation=rel(truth_ab,truth_ba)
    fit={a:(z["base"][f],z[a][f])for a in ("A","B","C")}
    cal={a:(z["base"][c],z[a][c])for a in ("A","B","C")}
    chart_result={}
    try:
        r=acquire_latent_chart(fit,cal,seed=PROJ_SEED)
        chart_result={k:v for k,v in vars(r).items()if k!="model"}
        if r.model is not None:
            model=r.model
            chart_result["held_single"]={a:rel(z[a][h],model.apply_path(z["base"][h],(a,)))for a in fit}
            chart_result["held_AB"]=rel(z["AB"][h],model.apply_path(z["base"][h],("A","B")))
            chart_result["held_BA"]=rel(z["BA"][h],model.apply_path(z["base"][h],("B","A")))
    except (ValueError,np.linalg.LinAlgError)as e:
        chart_result={"status":"source_or_rank_refused","reason":str(e)}
    centered_chart={}
    try:
        # Exploratory detached common-mode removal, no claim of native
        # operation or learned translation authority.
        rf=acquire_latent_chart({a:(centered_z["base"][f],centered_z[a][f])for a in ("A","B","C")},
            {a:(centered_z["base"][c],centered_z[a][c])for a in ("A","B","C")},seed=PROJ_SEED)
        centered_chart={k:v for k,v in vars(rf).items()if k!="model"}
        if rf.model:
            centered_chart["held_single"]={a:rel(centered_z[a][h],rf.model.apply_path(centered_z["base"][h],(a,)))for a in ("A","B","C")}
    except (ValueError,np.linalg.LinAlgError)as e:
        centered_chart={"status":"source_or_rank_refused","reason":str(e)}
    controls={};dense={};dense_real={};ridge={}
    for name in ("A","B","C"):
        xx=z["base"][f];yy=z[name][f]
        w,sv=procrustes_unqualified(xx,yy);dense[name]=w
        xr=mats["base"][f];yr=mats[name][f]
        wr,svr=procrustes_unqualified(xr,yr);dense_real[name]=wr
        lam=max(float(np.trace(xr.T@xr)/xr.shape[1])*1e-2,1e-9)
        rr=np.linalg.solve(xr.T@xr+lam*np.eye(xr.shape[1]),xr.T@yr);ridge[name]=rr
        qdense={}
        try:
            q=fit_known_blocks(xx,yy,z["base"][c],z[name][c],(tuple(range(D)),))
            qdense={k:v for k,v in vars(q).items()if k!="operator"}
        except ValueError as e:qdense={"status":"source_or_rank_refused","reason":str(e)}
        qm={}
        try:
            q=acquire(xx,yy,z["base"][c],z[name][c],fit_gain=False)
            qm={k:v for k,v in vars(q).items()if k!="operator"}
            if q.operator is not None:qm["held_error"]=rel(z[name][h],q.operator.apply(z["base"][h]))
        except ValueError as e:qm={"status":"source_or_rank_refused","reason":str(e)}
        controls[name]={"identity_held":rel(mats[name][h],mats["base"][h]),
          "pooled_mean_held":rel(mats[name][h],np.broadcast_to(yr.mean(axis=0),mats[name][h].shape)),
          "fixed_input_operator_on_response_held":rel(z[name][h],z["base"][h]@transforms[name]),
          "dense_complex_qualified":qdense,"dense_complex_raw_fit_cal":rel(z[name][c],z["base"][c]@w),
          "dense_complex_raw_fit_held":rel(z[name][h],z["base"][h]@w),
          "dense_complex_cross_singular_values":sv.tolist(),
          "dense_real_raw_fit_cal":rel(mats[name][c],mats["base"][c]@wr),
          "dense_real_raw_fit_held":rel(mats[name][h],mats["base"][h]@wr),
          "dense_real_cross_singular_values":svr.tolist(),
          "ridge_nonunitary_held":rel(mats[name][h],mats["base"][h]@rr),"monomial":qm,
          "held_variation_scaled_error":{
              "identity":contrast_error(mats[name][h],mats["base"][h],means[name]),
              "pooled_mean":contrast_error(mats[name][h],np.broadcast_to(means[name],mats[name][h].shape),means[name]),
              "fixed_input_operator":contrast_error(mats[name][h],pack_complex(z["base"][h]@transforms[name]),means[name]),
              "dense_complex":contrast_error(mats[name][h],pack_complex(z["base"][h]@w),means[name]),
              "dense_real":contrast_error(mats[name][h],mats["base"][h]@wr,means[name]),
              "ridge":contrast_error(mats[name][h],mats["base"][h]@rr,means[name])}}
    comp={}
    for name,ops in (("AB",("A","B")),("BA",("B","A"))):
        a,b=ops
        comp[name]={"identity":rel(mats[name][h],mats["base"][h]),
           "fixed_input_operator":rel(z[name][h],z["base"][h]@transforms[name]),
           "raw_dense_complex_composition":rel(z[name][h],z["base"][h]@dense[a]@dense[b]),
           "raw_dense_real_composition":rel(mats[name][h],mats["base"][h]@dense_real[a]@dense_real[b]),
           "ridge_nonunitary_composition":rel(mats[name][h],mats["base"][h]@ridge[a]@ridge[b]),
           "held_variation_scaled_error":{
             "identity":contrast_error(mats[name][h],mats["base"][h],means[name]),
             "fixed_input_operator":contrast_error(mats[name][h],pack_complex(z["base"][h]@transforms[name]),means[name]),
             "dense_complex":contrast_error(mats[name][h],pack_complex(z["base"][h]@dense[a]@dense[b]),means[name]),
             "dense_real":contrast_error(mats[name][h],mats["base"][h]@dense_real[a]@dense_real[b],means[name]),
             "ridge":contrast_error(mats[name][h],mats["base"][h]@ridge[a]@ridge[b],means[name])}}
    return {"rank_complex":audits,"rank_real":audits_real,"gram_relative_distortion":gram,
      "fit_mean_centered_rank":contrast_rank,"fit_mean_centered_gram_distortion":contrast_gram,
      "source_variation_fraction":contrast_fraction,
      "held_AB_BA_response_relative_separation":separation,
      "held_AB_BA_variation_scaled_separation":contrast_error(truth_ab,truth_ba,means["AB"]),
      "latent_chart":chart_result,"fit_centered_chart_diagnostic":centered_chart,
      "single_controls":controls,"composite_controls":comp}


def projection_audit(rows,records):
    full=np.asarray([records[r["id"]]["base"]["mesh_trace_full"]for r in rows],dtype=float)
    p=np.asarray([records[r["id"]]["base"]["mesh_projected64"]for r in rows],dtype=float)
    x=full@full.T;y=p@p.T
    scale=full.shape[1]/p.shape[1]
    fit=[j for j,r in enumerate(rows)if r["split"]=="fit"]
    fc=full-full[fit].mean(axis=0);pc=p-p[fit].mean(axis=0)
    return {"full_rank":rank_audit(full),"projected_rank":rank_audit(p),
      "fit_mean_centered_full_rank":rank_audit(fc),"fit_mean_centered_projected_rank":rank_audit(pc),
      "fit_mean_centered_gram_distortion_scaled":rel(fc@fc.T,pc@pc.T*scale),
      "orthonormal_width":p.shape[1],"full_width":full.shape[1],
      "mean_squared_norm_retained":float(np.sum(p*p)/max(np.sum(full*full),1e-300)),
      "gram_distortion_unscaled":rel(x,y),"gram_distortion_isotropic_rescale":rel(x,y*scale)}


def physical_geometry_audit(rows,records):
    """Measure actual full Mesh geometry before arbitrary projection, and
    verify delivered FP32 sensory transforms preserved their own Gram."""
    idx={s:[j for j,r in enumerate(rows)if r["split"]==s]for s in SPLITS}
    m={a:np.asarray([records[r["id"]][a]["mesh_trace_full"]for r in rows],dtype=float)for a in ARMS}
    x={a:np.asarray([records[r["id"]][a]["sent_input"]for r in rows],dtype=float)for a in ARMS}
    means={a:m[a][idx["fit"]].mean(axis=0)for a in ARMS}
    c={a:m[a]-means[a]for a in ARMS}
    report={}
    for a in ARMS:
        aa=[records[r["id"]][a]for r in rows]
        report[a]={"full_mesh_rank":{s:rank_audit(m[a][i])for s,i in idx.items()},
          "fit_mean_centered_mesh_rank":{s:rank_audit(c[a][i])for s,i in idx.items()},
          "full_mesh_gram_distortion":{s:rel(m["base"][i]@m["base"][i].T,m[a][i]@m[a][i].T)for s,i in idx.items()},
          "full_mesh_centered_gram_distortion":{s:rel(c["base"][i]@c["base"][i].T,c[a][i]@c[a][i].T)for s,i in idx.items()},
          "input_gram_distortion":{s:rel(x["base"][i]@x["base"][i].T,x[a][i]@x[a][i].T)for s,i in idx.items()},
          "eventful_ticks":sum(r["eventful_ticks"]for r in aa),
          "spikes_total":sum(r["zone_spikes_total"]for r in aa),
          "physical_ms_median":float(np.median([r["physical_ms"]for r in aa])),
          "dose_angles": [float(np.min([r["dose_angle_rad"]for r in aa])),float(np.max([r["dose_angle_rad"]for r in aa]))],
          "input_norm_min_max":[float(np.min(np.linalg.norm(x[a],axis=1))),float(np.max(np.linalg.norm(x[a],axis=1)))]}
    h=idx["held"]
    return {"by_arm":report,"held_AB_BA_input_relative_separation":rel(x["AB"][h],x["BA"][h]),
      "held_AB_BA_full_mesh_relative_separation":rel(m["AB"][h],m["BA"][h]),
      "held_AB_BA_full_mesh_variation_scaled_separation":contrast_error(m["AB"][h],m["BA"][h],means["AB"]),
      "held_AB_BA_full_mesh_distinct_rows":int(np.sum(np.any(m["AB"][h]!=m["BA"][h],axis=1))),
      "held_base_full_mesh_variation_fraction":float(np.linalg.norm(c["base"][h])/max(np.linalg.norm(m["base"][h]),1e-300))}



def run(seed,assets,outpath,full_verify_every=24):
    import ziwago.organism.integrated as m
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
    req(blob(inspect.getfile(m))==HMT14_INTEGRATED,"exact HMT14 integrated overlay missing")
    req(blob(inspect.getfile(ZiwagoPureSynapticDialogueOrganismV14))==FLAT_SHA,"exact Flat baseline missing")
    c=make_core(seed,assets);rng=np.random.default_rng(seed+421)
    d={"seed":seed,"status":"preflight","integrated_sha":HMT14_INTEGRATED,"flat_sha":FLAT_SHA,
       "scope":"actual nonplastic fixed-window Mesh response equivariance, no decoder/target learning",
       "arm_names":list(ARMS),"angle_rad":ANGLE,"physical_ticks":0,"windows":0,"records":{},
       "rollback":{"dynamic_verified":0,"full_verified":0,"weight_audits":0,"dynamic_weight_audits":0,"baseline_replays":0}}
    def save():
        tmp=outpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(d,allow_nan=False));tmp.replace(outpath)
    save()
    try:
        c.configure_online_learning(enabled=False)
        rows,pools=source_inventory(c,seed);d["rows"]=rows;d["split_pools"]=pools
        actions=make_actions(seed)
        d["input_operators"]={a:pack_complex(actions[a]).tolist()for a in ARMS}
        outside=c.export_runtime_state();outside_pin=data_sha256(outside)
        d["outside_initial_sha"]=outside_pin
        with c.evaluation_context(strict_content=True):
            initial=c.export_runtime_state();pin=data_sha256(initial)
            dy=c.export_language_dynamic_state(include_synapse_matrices=True);dy_pin=data_sha256(dy)
            initial_weights=weight_tensors(initial);dynamic_weights=weight_tensors(dy)
            d["rollback"].update(initial_full_sha=pin,initial_dynamic_sha=dy_pin,
                weight_paths=[list(p)for p in initial_weights],dynamic_weight_paths=[list(p)for p in dynamic_weights])
            duration=int(c._require_life().cfg.ticks_per_token);req(duration==4,"predeclared equal 4-tick window")
            d["ticks_per_window"]=duration
            d["status"]="running";save()
            projection_q=None
            full_count=0
            total=0
            def restore(force_full=False):
                c.load_language_dynamic_state(dy)
                snap=c.export_language_dynamic_state(include_synapse_matrices=True)
                req(data_sha256(snap)==dy_pin,"dynamic snapshot+RNG rollback mismatch")
                d["rollback"]["dynamic_verified"]+=1
                if force_full:
                    req(data_sha256(c.export_runtime_state())==pin,"full snapshot rollback mismatch")
                    d["rollback"]["full_verified"]+=1
            def present(sent,verify_full=False):
                nonlocal total,projection_q
                t0=int(c.chemistry.tick);c0=int(c.moe_cortex.global_clock_tick)
                st=perf_counter()
                out=c._require_life().present(c,torch.as_tensor(sent,dtype=torch.float32),
                    plastic_override=False,hippocampal_learning_override=False,dwell_refractory_continuation=False,
                    capture_refractory_dwell=False,stop_on_zonal_event=False,token_event_at_start=True)
                elapsed=perf_counter()-st
                nt=int(c.chemistry.tick)-t0
                req(nt==duration and int(c.moe_cortex.global_clock_tick)==c0+duration,"physical tick disagreement")
                d["physical_ticks"]+=nt;d["windows"]+=1;total+=1
                observed=capture_window(c,out,t0,duration);observed["physical_ms"]=elapsed*1000
                if projection_q is None:
                    projection_q=projection(len(observed["mesh_trace_full"]))
                    d["projection"]={"shape":list(projection_q.shape),"seed":PROJ_SEED,"sha":bytes_hash(projection_q),
                        "max_orthogonality_error":float(np.max(abs(projection_q.T@projection_q-np.eye(WIDTH))))}
                vec=np.asarray(observed["mesh_trace_full"],dtype=float)
                req(vec.shape==(projection_q.shape[0],),"Mesh observation width changed")
                observed["mesh_projected64"]=(vec@projection_q).tolist()
                after_dynamic=c.export_language_dynamic_state(include_synapse_matrices=True)
                req(not weight_changes(dynamic_weights,after_dynamic),"named dynamic weight changed during read")
                d["rollback"]["dynamic_weight_audits"]+=1
                if verify_full:
                    after=c.export_runtime_state(reuse_tensors=True)
                    req(not weight_changes(initial_weights,after),"named full learned weight changed during read")
                    d["rollback"]["weight_audits"]+=1
                return observed
            for index in rng.permutation(len(rows)):
                row=rows[int(index)];rec={};x=np.asarray(row["input"],dtype=np.float64)
                for arm in rng.permutation(ARMS):
                    verify=(total%full_verify_every==0)
                    restore(force_full=verify)
                    a=pack_complex(unpack_real(x)@actions[arm]).astype(np.float32)
                    angle=float(np.arccos(np.clip(float(unit(a.astype(float))@unit(x)),-1.,1.)))
                    if arm in ("A","B","C"):
                        req(abs(angle-ANGLE)<2e-6,"single operation dose mismatch")
                    req(abs(float(np.linalg.norm(a.astype(float)))-np.linalg.norm(x))<2e-7,"norm mismatch")
                    rr=present(a,verify_full=verify)
                    rr["input_sha"]=bytes_hash(a);rr["sent_input"]=a.tolist();rr["dose_angle_rad"]=angle
                    rec[str(arm)]=rr
                d["records"][row["id"]]=rec
                # Predeclared replay for first 2 source IDs in each split.
                if row["id"].endswith(("-000","-001")):
                    restore(force_full=True);replay=present(np.asarray(row["input"],dtype=np.float32),verify_full=True)
                    req(replay["mesh_trace_full"]==rec["base"]["mesh_trace_full"]and replay["l5_raw"]==rec["base"]["l5_raw"]and
                        [f["zone_spike_sha"]for f in replay["frames"]]==[f["zone_spike_sha"]for f in rec["base"]["frames"]],
                        "stock replay mismatch after rollback")
                    d["rollback"]["baseline_replays"]+=1
                    rec["baseline_replay"]=replay
                if len(d["records"])%8==0:
                    save();print(seed,len(d["records"]),"rows",d["physical_ticks"],"ticks",flush=True)
            restore(force_full=True)
            d["analysis"]={kind:response_eval(rows,d["records"],actions,kind)for kind in ("mesh_projected64","l5_pooled64","l5_native64")}
            d["projection_audit"]=projection_audit(rows,d["records"])
            d["physical_geometry_audit"]=physical_geometry_audit(rows,d["records"])
        req(data_sha256(c.export_runtime_state())==outside_pin,"outer strict evaluation rollback mismatch")
        d["rollback"]["outer_full_verified"]=True;d["status"]="complete";save()
    except BaseException as e:
        d.update(status="failed",error=type(e).__name__+": "+str(e));save();raise
    finally:c.close()
    return d


def reanalyze(outpath):
    d=json.loads(outpath.read_text())
    req(d.get("status")=="complete","require completed physical receipt before reanalysis")
    actions={a:unpack_real(np.asarray(v))for a,v in d["input_operators"].items()}
    d["analysis"]={kind:response_eval(d["rows"],d["records"],actions,kind)for kind in ("mesh_projected64","l5_pooled64","l5_native64")}
    d["projection_audit"]=projection_audit(d["rows"],d["records"])
    d["physical_geometry_audit"]=physical_geometry_audit(d["rows"],d["records"])
    d["analysis_scope"]="raw+FIT-mean centered diagnostic; no new native ticks"
    temp=outpath.with_suffix(".tmp");temp.write_text(json.dumps(d,allow_nan=False));temp.replace(outpath)
    return d


def _typed_array(a,dtype):
    import base64
    v=np.ascontiguousarray(np.asarray(a,dtype=dtype))
    # Verify exact JSON numerical roundtrip; fallback to float64 is decided
    # by caller only for fields known to originate from float64.
    if v.tolist()!=a:
        raise ValueError(f"typed array conversion would change data: {dtype}")
    return {"__typed_array__":str(v.dtype),"shape":list(v.shape),
            "base64":base64.b64encode(v.tobytes()).decode("ascii")}


def _decode_typed(a):
    import base64
    if not isinstance(a,dict)or "__typed_array__" not in a:
        return a
    dtype=np.dtype(a["__typed_array__"])
    if dtype.kind not in "fiu"or dtype.itemsize>8:
        raise ValueError("invalid packed numeric dtype")
    raw=base64.b64decode(a["base64"],validate=True)
    return np.frombuffer(raw,dtype=dtype).reshape(a["shape"]).tolist()


def pack_receipt(data):
    """Lossless smaller portable JSON: explicit typed array bytes, no pickle."""
    import copy
    d=copy.deepcopy(data)
    for r in d["records"].values():
        for arm in r.values():
            for field,dtype in (("mesh_trace_full","<f4"),("l5_raw","<f4"),("l5_pooled64","<f4"),
                 ("l5_native64","<f4"),("mesh_projected64","<f8"),("sent_input","<f4")):
                if field in arm:arm[field]=_typed_array(arm[field],dtype)
            full=_decode_typed(arm["mesh_trace_full"]);offset=0
            for f in arm["frames"]:
                n=len(f["mesh"])
                if f["mesh"]!=full[offset:offset+n]:
                    raise ValueError("frame Mesh is not exact temporal trace")
                f["mesh"]={"__mesh_trace_slice__":[offset,n]};offset+=n
                for field,dtype in (("mesh_final_source","<i2"),("router_input","<f4"),("zone_atp_ado_load","<f4")):
                    f[field]=_typed_array(f[field],dtype)
            if offset!=len(full):raise ValueError("incomplete Mesh trace packing")
    d["packing_format"]="BLUE-native-chart-typed-v1"
    return d


def unpack_receipt(data):
    import copy
    d=copy.deepcopy(data)
    if d.pop("packing_format",None)!="BLUE-native-chart-typed-v1":
        raise ValueError("unsupported receipt packing")
    for r in d["records"].values():
        for arm in r.values():
            for field in ("mesh_trace_full","l5_raw","l5_pooled64","l5_native64","mesh_projected64","sent_input"):
                if field in arm:arm[field]=_decode_typed(arm[field])
            full=arm["mesh_trace_full"]
            for f in arm["frames"]:
                offset,n=f["mesh"]["__mesh_trace_slice__"]
                f["mesh"]=full[offset:offset+n]
                for field in ("mesh_final_source","router_input","zone_atp_ado_load"):
                    f[field]=_decode_typed(f[field])
    return d


def packed_file(source,target):
    import lzma
    opener=lzma.open if source.suffix==".xz"else open
    with opener(source,"rt")as stream:data=json.load(stream)
    compact=pack_receipt(data)
    req(unpack_receipt(compact)==data,"packed receipt logical roundtrip failed")
    with lzma.open(target,"wt",preset=6)as stream:json.dump(compact,stream,allow_nan=False,separators=(",",":"))
    print("verified packed receipt",target,target.stat().st_size,flush=True)



def canonical_receipt_sha(d):
    return sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def shard_packed(source,manifest_path,max_bytes=600*1024):
    """Split compressed packed receipt into transport shards, verify rebuild."""
    import lzma
    req(0<max_bytes<700*1024,"shard byte cap must fit connector")
    payload=source.read_bytes()
    packed=json.loads(lzma.decompress(payload))
    unpacked=unpack_receipt(packed)
    source_sha=canonical_receipt_sha(unpacked)
    names=[];parts=[]
    prefix=source.name.removesuffix(".json.xz")
    for start in range(0,len(payload),max_bytes):
        piece=payload[start:start+max_bytes]
        path=manifest_path.parent/f"{prefix}.part{len(parts):03d}.xz"
        path.write_bytes(piece);parts.append(piece)
        names.append({"path":path.name,"nbytes":len(piece),"sha256":sha256(piece).hexdigest()})
    rebuilt=b"".join((manifest_path.parent/r["path"]).read_bytes()for r in names)
    req(rebuilt==payload,"shard byte reconstruction mismatch")
    decoded=unpack_receipt(json.loads(lzma.decompress(rebuilt)))
    req(canonical_receipt_sha(decoded)==source_sha and decoded==unpacked,"typed logical reconstruction mismatch")
    manifest={"format":"BLUE-native-chart-shards-v1","packed_nbytes":len(payload),
        "packed_sha256":sha256(payload).hexdigest(),"logical_data_canonical_sha256":source_sha,
        "parts":names,"byte_reconstruction_verified":True,"typed_data_reconstruction_verified":True}
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
    print("verified shards",manifest_path,len(parts),"packed bytes",len(payload),flush=True)


def rebuild_shards(manifest_path,target):
    """Reconstruct packed compressed byte stream with all digest checks."""
    import lzma
    m=json.loads(manifest_path.read_text())
    req(m["format"]=="BLUE-native-chart-shards-v1","invalid manifest")
    parts=[]
    for row in m["parts"]:
        name=row["path"]
        req(Path(name).name==name,"shard manifest must contain local filenames")
        piece=(manifest_path.parent/name).read_bytes()
        req(len(piece)==row["nbytes"]and sha256(piece).hexdigest()==row["sha256"],"shard SHA mismatch")
        parts.append(piece)
    packed=b"".join(parts)
    req(len(packed)==m["packed_nbytes"]and sha256(packed).hexdigest()==m["packed_sha256"],"packed SHA mismatch")
    data=unpack_receipt(json.loads(lzma.decompress(packed)))
    req(canonical_receipt_sha(data)==m["logical_data_canonical_sha256"],"source logical SHA mismatch")
    target.write_text(json.dumps(data,allow_nan=False))
    print("rebuilt and verified exact typed receipt",target,flush=True)



def main():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int)
    p.add_argument("--assets",type=Path)
    p.add_argument("--reanalyze",action="store_true")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--pack-source",type=Path)
    p.add_argument("--shard-source",type=Path)
    p.add_argument("--rebuild-manifest",type=Path)
    p.add_argument("--full-verify-every",type=int,default=24)
    a=p.parse_args()
    if a.shard_source:
        shard_packed(a.shard_source,a.out);return
    if a.rebuild_manifest:
        rebuild_shards(a.rebuild_manifest,a.out);return
    if a.pack_source:
        packed_file(a.pack_source,a.out);return
    if a.reanalyze:
        r=reanalyze(a.out);print("reanalyzed",r["seed"],r["physical_ticks"],flush=True);return
    req(a.seed is not None and a.assets is not None and a.full_verify_every>=1,"seed, assets, positive audit interval required")
    r=run(a.seed,a.assets,a.out,a.full_verify_every)
    print(a.seed,r["status"],r["physical_ticks"],flush=True)

if __name__=="__main__":main()
