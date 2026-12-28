"""Detached temporal retention audit of the actual CorticalSynapticMesh and Coincidence SLL."""
from __future__ import annotations
import argparse, copy, dataclasses, hashlib, json, math, random, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256
from ziwago.cortex import moe_cortex as mc
from ziwago.cortex.spiking_language import without_prediction_credit

PIN="4aa429014f4a06ddc96b5140081389e98d477b6b"
ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783","merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
WORDS=("green","yellow","orange","purple","green","yellow","orange","purple")
PREF=4
VOCAB=50257

def h(x):
    return data_sha256(x)

def same(x,y):
    # data_sha256 validates exact tensor bits, dtype and shape.
    if h(x)!=h(y):
        raise AssertionError("raw content differs")

def dist(x,y):
    d=(x.double()-y.double()).abs()
    return {"l1":float(d.sum()),"linf":float(d.max()),"l2":float(d.norm()),"exact":h(x)==h(y)}

def assert_close_inequality(d,b):
    if not (math.isfinite(d) and math.isfinite(b) and d<=b+1e-11):
        raise AssertionError(f"real-arithmetic inequality failed: {d} > {b}")

def matrix_for(mesh):
    weights=mesh.recurrent_connection_weights.detach().cpu().double()
    targets=mesh.recurrent_targets.detach().cpu()
    p=mesh.n_population
    if not bool(torch.isfinite(weights).all() and (weights>=0).all() and (targets>=0).all() and (targets<p).all()):
        raise ValueError("matrix bound requires finite nonnegative native map")
    M=torch.zeros((p,p),dtype=torch.float64)
    M.scatter_add_(1,targets,weights)
    return (.85*torch.eye(p,dtype=torch.float64)+.15*M),M

def coeffs(T,retention):
    if not (math.isfinite(retention) and 0<=retention<=1 and bool(torch.isfinite(T).all() and (T>=0).all())):
        raise ValueError("positive finite transition required")
    return {"l1":float(T.sum(1).max())*retention,"linf":float(T.sum(0).max())*retention}

def ideal(x,T,r,z):
    return torch.maximum(z.double(),r*(x.double()@T)).clamp(0,2)

def maps(mesh):
    return h([mesh.zone_targets,mesh.zone_connection_weights,mesh.recurrent_targets,mesh.recurrent_connection_weights])

def sll_statics(loop):
    return h([loop.w_projector,loop.mesh_vector_encoder,loop.temporal_encoder,
              list(loop.token_ids),dict(loop.token_to_col),getattr(loop,"decoder_axis",None)])

def chem_payload(c):
    if c is None:
        raise AssertionError("missing actual chemistry")
    return [c.phase,c.zone_state,c.global_state,c.reference_state,c.mesh_phasic_da_enabled]

def payload(f):
    return [list(f.active_zone_ids),f.zone_weights,f.spikes_by_zone,chem_payload(f.chemistry),
            f.prediction_error_by_zone,f.zone_afferents,f.router_input]

def retime(f,tick):
    # Counterfactual permutation of the whole already observed bundle, not
    # a claim that upstream physiology would produce it in this new order.
    return dataclasses.replace(f,tick_id=tick,chemistry=dataclasses.replace(f.chemistry,tick_id=tick))

def observed_frame(f,p):
    return dataclasses.replace(f,
        mesh_activity=p.activity.detach().clone(),
        mesh_winner_zones=p.winner_zone.detach().clone(),
        mesh_final_source=p.final_source.detach().clone(),
        mesh_ne_surprise_gain=p.ne_surprise_gain_by_zone.detach().clone(),
        mesh_zonal_eligibility=p.zonal_eligibility,mesh_recurrent_eligibility=p.recurrent_eligibility,
        recurrent_telemetry=dict(p.telemetry),
        # not recomputed: ancillary receiver-specific fields not consumed by
        # default CoincidenceLanguageLoop. Reject use of alternative codes.
        cell_source_mass=None, voltage_rows=None, cell_contacts=None)

def winner(mesh,f,p):
    proj=mc._project_zonal_events(f.spikes_by_zone.detach().float(),mesh.zone_targets,
                                 mesh.zone_connection_weights,mesh.connections_per_source)
    q=(proj*f.zone_weights.float().clamp_min(0).view(mesh.n_zones,1,1)
         *p.local_chemical_gain.view(mesh.n_zones,1,1)
         *p.ne_surprise_gain_by_zone.view(mesh.n_zones,1,1)
         *p.global_release_gain)
    v,i=q.max(0)
    ids=torch.where(v>0,i,torch.full_like(i,-1))
    same(ids,p.winner_zone)
    return v

def step(mesh,f):
    old=mesh.population_state.clone()
    p=mesh.integrate(f.spikes_by_zone,f.zone_weights,chemistry=f.chemistry,tick_id=f.tick_id,
                     capture_eligibility=f.mesh_zonal_eligibility is not None,
                     prediction_error_by_zone=f.prediction_error_by_zone,
                     enable_ne_surprise_gain=True)
    return old,p,winner(mesh,f,p)

def source_counts(f):
    return {"raw_source_count":int(f.spikes_by_zone.count_nonzero()),
            "fresh":int((f.mesh_final_source>=0).sum()),
            "recurrent":int((f.mesh_final_source==-2).sum()),
            "silent":int((f.mesh_final_source==-1).sum())}

def output(loop,fs,onset,actual_out=None):
    # Only native fields consumed by default Coincidence SLL. No new decoder,
    # no altered token list, no teacher target, no modified W.
    out=SimpleNamespace(zone_event_frames=tuple(fs),language_onset=onset) if actual_out is None else actual_out
    if actual_out is not None:
        out.language_onset=onset
    with without_prediction_credit(loop):
        scores=loop.predict(out,loop.token_ids)
    features=loop.last_features.clone()
    if not bool(torch.isfinite(scores).all()) or scores.shape!=(VOCAB,):
        raise AssertionError("full native score invalid")
    read=loop.decoder_input(features).clone()
    same(scores,(read.to(loop.w_projector) @ loop.w_projector).to(features))
    return {"scores":scores.clone(),"features":features,
            "read":read,
            "mesh_ticks":loop.last_mesh_population_ticks.clone(),
            "event":bool(loop.last_spike_nonzero)}

def score_report(a,b):
    both=a["event"] and b["event"]
    return {"events":[a["event"],b["event"]],
            "heldout_semantics":False,"scores":dist(a["scores"],b["scores"]),
            "features":dist(a["features"],b["features"]),"decoder_read":dist(a["read"],b["read"]),
            "mesh_ticks_after_gate":dist(a["mesh_ticks"],b["mesh_ticks"]),
            "component_l2":[dist(x,y)["l2"] for x,y in zip(a["features"].split((64,64,256,128,4)),b["features"].split((64,64,256,128,4)))],
            "rank_comparison_available":both,
            "top1_ids":[int(a["scores"].argmax()) if both else None,int(b["scores"].argmax()) if both else None],
            "score_sha":[h(a["scores"]),h(b["scores"])]}

def self_test():
    T=torch.tensor([[.9,.1],[.3,.7]],dtype=torch.float64)
    x=torch.tensor([[.1,.8]],dtype=torch.float64)
    y=torch.tensor([[.9,.2]],dtype=torch.float64); z=torch.tensor([[.5,.1]],dtype=torch.float64)
    r=.7; L=coeffs(T,r)
    d=dist(x,y); new=dist(ideal(x,T,r,z),ideal(y,T,r,z))
    for k in ("l1","linf"):assert_close_inequality(new[k],L[k]*d[k])
    assert L["l1"]==.7 and L["linf"]>.7
    try: coeffs(torch.tensor([[-.1]]),.7)
    except ValueError: pass
    else: raise AssertionError("negative map erroneously admitted")
    assert ideal(torch.zeros_like(x),T,r,torch.zeros_like(x)).count_nonzero()==0
    print(json.dumps({"self_test":"4 checks passed"}))

def run(args):
    torch.set_num_threads(1);torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    head=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    dirty=subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip()
    if head!=PIN or dirty:raise ValueError(f"unexpected source pin or tracked changes {head} {dirty[:80]}")
    source0=runtime_source_sha256()
    assets={name:hashlib.sha256((args.assets/"data/gpt2"/name).read_bytes()).hexdigest() for name in ASSETS}
    if assets!=ASSETS:raise ValueError("public tokenizer pin mismatch")
    core=ZiwagoPureSynapticDialogueOrganismV14(root=args.assets,workers=1,cpu_threads=1,
          seed=args.seed,cortical_shape=(4,256),speech_representation="coincidence",collect_telemetry=False)
    loop=core.spiking_language_loop
    if loop.architecture_id!=loop.ARCHITECTURE or getattr(loop,"decoder_axis",None) is not None:
        raise AssertionError("native default representation required")
    if set(core._id_to_token_raw)!=set(range(VOCAB)):raise AssertionError("incomplete real BPE inventory")
    loop.ensure_tokens(list(range(VOCAB)))
    core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    if not bool(getattr(core,"mesh_ne_surprise_gain_enabled",True)):raise AssertionError("default NE actuator disabled")
    mesh=core.moe_cortex.synaptic_mesh
    initial_mesh=mc.export_runtime_tree(mesh)
    mesh0=h(initial_mesh)
    map0=maps(mesh);W0=sll_statics(loop)
    dyn0=loop.export_dynamic_state_dict(); d0=h(dyn0)
    ids=[core.encode_text(s) for s in WORDS]
    if not all(len(v)==1 for v in ids):raise AssertionError("expected single native token each")
    tape=[]; observed=[]; priors=[]; windows=[]
    for i,token in enumerate(ids):
        x=core._transmit_temporal_vector(core.get_vec64(token[0]))
        out=core.life.present(core,x.view(1,64),plastic_override=False,
                              hippocampal_learning_override=False,
                              dwell_refractory_continuation=False,stop_on_zonal_event=False)
        fs=copy.deepcopy(tuple(out.zone_event_frames))
        if not fs or any(f.chemistry is None for f in fs):raise AssertionError("actual owner event coverage missing")
        priors.append(loop.export_dynamic_state_dict())
        read=output(loop,fs,i==0,actual_out=out)
        observed.append(read)
        tape.extend(fs);windows.append(len(fs))
    actual_mesh_end=h(mc.export_runtime_tree(mesh))
    native_dyn_end=loop.export_dynamic_state_dict()
    actual_dyn_end=h(native_dyn_end)
    def global_rng():
        n=np.random.get_state()
        return h([random.getstate(),torch.get_rng_state(),[n[0],n[1].astype(np.int64).tolist(),n[2],n[3],n[4]]])
    replay_rng=global_rng()
    if maps(mesh)!=map0 or sll_statics(loop)!=W0:raise AssertionError("fixed weights changed")
    if len(windows)!=len(WORDS) or sum(windows)!=len(tape):raise AssertionError("incomplete tape")
    ticks=[f.tick_id for f in tape]
    if any(b!=a+1 for a,b in zip(ticks,ticks[1:])):raise AssertionError("unobserved physical gap")
    if {f.chemistry.phase for f in tape}!={"awake"}:raise AssertionError("different phases; matched awake diagnostic abstains")
    prefix_n=sum(windows[:PREF])
    T,M=matrix_for(mesh)
    # Reverse prefix complete frames; retime only to actual slot tick, never
    # invent a chemistry sample, source raster or interval.
    permutations={"stock":tape,"reversed_prefix":[retime(f,t) for f,t in zip(tape[:prefix_n][::-1],ticks[:prefix_n])]+tape[prefix_n:],
                  "zero_boundary":tape}
    assert sorted(h(payload(f)) for f in tape[:prefix_n])==sorted(h(payload(f)) for f in permutations["reversed_prefix"][:prefix_n])
    results={};retakes={}; restores={}
    for name,seq in permutations.items():
        isolated=copy.deepcopy(mesh)
        isolated=mc.load_runtime_tree(isolated,initial_mesh,_remove_missing_attributes=True)
        if h(mc.export_runtime_tree(isolated))!=mesh0:raise AssertionError("initial native Mesh restore")
        loop.load_dynamic_state_dict(dyn0)
        if h(loop.export_dynamic_state_dict())!=d0:raise AssertionError("initial SLL dynamic restore")
        ix=0;rows=[];sll=[];fs_by_window=[]
        for wi,n in enumerate(windows):
            frames=[]
            for j in range(n):
                if ix==prefix_n and name=="zero_boundary":
                    # Exact intervention on recurrence only at boundary, not
                    # fake silent ticks or rewound physical time.
                    isolated.population_state.zero_()
                f=seq[ix];old,p,z=step(isolated,f)
                frame=observed_frame(f,p)
                if name=="stock":
                    for k in ("mesh_activity","mesh_winner_zones","mesh_final_source","mesh_ne_surprise_gain","mesh_zonal_eligibility","mesh_recurrent_eligibility"):
                        same(getattr(frame,k),getattr(tape[ix],k))
                frames.append(frame)
                y=ideal(old,T,p.recurrent_retention,z)
                rnd=dist(p.activity,y)
                rows.append(dict(tick=f.tick_id,input_sha=h(payload(f)),phase=f.chemistry.phase,
                            original_tick=ticks[prefix_n-1-ix] if name=="reversed_prefix" and ix<prefix_n else f.tick_id,
                            old=old,out=p.activity.clone(),winner=z,retention=p.recurrent_retention,
                            coeff=coeffs(T,p.recurrent_retention),round_l1=rnd["l1"],round_linf=rnd["linf"],
                            counts=source_counts(frame),source=frame.mesh_final_source.clone(),
                            zone_eligibility=isolated.eligibility.clone(),recurrent_eligibility=isolated.recurrent_eligibility.clone()))
                ix+=1
            r=output(loop,frames,wi==0);sll.append(r);fs_by_window.append(frames)
            if name=="stock":
                for k in ("scores","features","read","mesh_ticks"):same(r[k],observed[wi][k])
                if r["event"]!=observed[wi]["event"]:raise AssertionError("native availability changed")
        end_mesh=h(mc.export_runtime_tree(isolated))
        end_dyn=h(loop.export_dynamic_state_dict())
        if name=="stock" and (end_mesh!=actual_mesh_end or end_dyn!=actual_dyn_end):
            raise AssertionError("stock same-owner replay state not exact")
        # Score the actual suffix using identical native pre-window SLL
        # dynamic state in each arm, to isolate Mesh from SLL-history drift.
        # This is detached diagnosis, not native live history transport.
        shared=[]
        for wi in range(PREF,len(windows)):
            loop.load_dynamic_state_dict(priors[wi])
            if h(loop.export_dynamic_state_dict())!=h(priors[wi]):raise AssertionError("shared SLL history admission")
            shared.append(output(loop,fs_by_window[wi],False))
        isolated=mc.load_runtime_tree(isolated,initial_mesh,_remove_missing_attributes=True)
        loop.load_dynamic_state_dict(dyn0)
        if h(mc.export_runtime_tree(isolated))!=mesh0 or h(loop.export_dynamic_state_dict())!=d0:
            raise AssertionError("terminal detached Mesh/SLL rollback mismatch")
        if sll_statics(loop)!=W0 or maps(isolated)!=map0:raise AssertionError("frozen weights mismatch")
        restores[name]={"mesh":mesh0,"sll_dynamic":d0,"final_mesh":end_mesh,"final_sll_dynamic":end_dyn}
        results[name]=(rows,sll,shared)
    # Exact shared-input recurrence comparison, neither labels nor free skill.
    comparisons={}
    base,base_read,base_shared=results["stock"]
    for name in ("reversed_prefix","zero_boundary"):
        rows,reads,shared=results[name]
        track=[]
        for i in range(prefix_n,len(tape)):
            a,b=base[i],rows[i]
            if a["input_sha"]!=b["input_sha"] or a["tick"]!=b["tick"] or a["retention"]!=b["retention"] or a["coeff"]!=b["coeff"]:
                raise AssertionError("same suffix admission failed")
            same(a["winner"],b["winner"])
            prev=dist(a["old"],b["old"]);next_=dist(a["out"],b["out"])
            for k in ("l1","linf"):assert_close_inequality(next_[k],a["coeff"][k]*prev[k]+a["round_"+k]+b["round_"+k])
            track.append(dict(tick=a["tick"],prev=prev,next=next_,coeff=a["coeff"],
                              roundoff_budget={k:a["round_"+k]+b["round_"+k] for k in ("l1","linf")},
                              final_source_diff_count=int((a["source"]!=b["source"]).sum()),
                              counts=[a["counts"],b["counts"]],
                              elig_l1=dist(a["zone_eligibility"],b["zone_eligibility"])["l1"],
                              rec_elig_l1=dist(a["recurrent_eligibility"],b["recurrent_eligibility"])["l1"]))
        initial=track[0]["prev"]["l1"]
        comparisons[name]=dict(prefix_final=dist(base[prefix_n-1]["out"],rows[prefix_n-1]["out"]),
              suffix_initial=track[0]["prev"],suffix=track,
              first_half_tick=next((x["tick"] for x in track if initial>0 and x["next"]["l1"]<=.5*initial),None),
              first_one_pct_tick=next((x["tick"] for x in track if initial>0 and x["next"]["l1"]<=.01*initial),None),
              first_exact_tick=next((x["tick"] for x in track if x["next"]["exact"]),None),
              longitudinal_reads=[score_report(base_read[i],reads[i]) for i in range(PREF,len(windows))],
              shared_history_reads=[score_report(a,b) for a,b in zip(base_shared,shared)])
    loop.load_dynamic_state_dict(native_dyn_end)
    if h(loop.export_dynamic_state_dict())!=actual_dyn_end or global_rng()!=replay_rng:
        raise AssertionError("producing SLL state or global RNG not restored")
    if runtime_source_sha256()!=source0 or subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()!=PIN:
        raise AssertionError("runtime source changed")
    if h(mc.export_runtime_tree(core.moe_cortex.synaptic_mesh))!=actual_mesh_end:
        raise AssertionError("isolated replay changed producing native Mesh")
    print(json.dumps(dict(source_pin=head,runtime_source_sha256=runtime_source_sha256(),seed=args.seed,
        assets=assets,architecture=loop.architecture_id,vocab_count=len(loop.token_ids),W_encoder_sha=W0,map_sha=map0,
        words=WORDS,token_ids=ids,windows=windows,actual_ticks=ticks,prefix_n=prefix_n,
        actual_capture=[{"tick":x.tick_id,"inputs_sha":h(payload(x)),"mesh_sha":h(x.mesh_activity),
                         "phase":x.chemistry.phase,**source_counts(x)} for x in tape],
        actual_reads=[dict(event=r["event"],scores_sha=h(r["scores"]),features_sha=h(r["features"])) for r in observed],
        matrix_max_outgoing=float(M.sum(1).max()),matrix_max_incoming=float(M.sum(0).max()),
        restores=restores,producing_sll_postcapture_restored=True,replay_global_rng_unchanged=True,comparisons=comparisons,scope="fresh actual Integrated.present token-vector capture; initialized full-vocab SLL, no acquired speech; counterfactual Mesh replay only; no native reversed Cortex run, no whole Flat rollback claim",
        torch_version=torch.__version__),allow_nan=False,sort_keys=True))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path);p.add_argument("--seed",type=int,default=71)
    p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test:self_test()
    else:run(a)
