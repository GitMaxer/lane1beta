#!/usr/bin/env python3
"""Wave 3 actual dendritic threshold intervention and native acquisition.

Disposable acquired owners, no checkpoint, no target IDs in route or decoding.
CPU/CUDA explicitly validated. CPU and CUDA reproducibility is not assumed.
Train A then B with original native spiking trainer, evaluate exact content+EOS
and old-case retention on true free generation, not teacher prefixes.
"""
from __future__ import annotations
import argparse,contextlib,json,random,sys,time,math,resource
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path[:0]=[str(ROOT),str(HERE.parent),str(HERE.parent/"wave2"),str(HERE)]
from multimodal import View,Record,Packet,TypingCore,LABELS
from ziwago.core.dendritic_binding import BranchBinding,BranchProfile
from evidence import Compiler,digest
from dataclasses import replace
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

RUNTIME=("505a685b5fcaaca8c9c5fd0e28fec3bd0b8103ef02219895612a7bcc187ffe48",234)
ASSETS={"vocab.json":"196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783",
        "merges.txt":"1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"}
MODES=("stock","typed","sham","opposite")
A="pragmatics.warning";B="role.agent"
LABEL_PAIR=(A,B)

# Annotation-only sources independent of native lessons and evaluation cases.
# B annotation is requested participant role, not identity or answer evidence.
NOUNS=("pump","furnace","valve","relay","filter","drum","switch","vent",
       "tower","motor","wheel","silo","screw","belt","coil","tank",
       "spring","panel","plate","bridge","gate","rail","fan","lever")
NAMES=("Ari","Emil","Milo","Noa","Ira","Omar","Mina","Jules","Lena","Vera","Nils","Ilya",
       "Ada","Hana","Dara","Miro","Bo","Niko","Zoe","Eli","Rui","Tara","Lio","Sara")

def annotation_texts():
    for i,(noun,name) in enumerate(zip(NOUNS,NAMES)):
        split="fit" if i<12 else "select" if i<18 else "cal"
        for y in (-1,1):
            # predeclared surface families rotate across groups, but lexical
            # warning/normal and giver/receiver cues recur; not unseen syntax.
            if y==1:
                a=(f"The {noun} signals alarm. Identify the condition.",
                   f"An alarm sounds at the {noun}. Report the status.",
                   f"A warning indicates trouble with the {noun}. Name the state.")[i%3]
                b=(f"{name} passed a note to Lee. Who gave it?",
                   f"{name} exchanged a card with Lee. Who initiated the action?",
                   f"A gift left {name} for Lee. Identify the giver.")[i%3]
            else:
                a=(f"The {noun} shows normal readings. Identify the condition.",
                   f"A routine reading appears at the {noun}. Report the status.",
                   f"A normal report arrives from the {noun}. Name the state.")[i%3]
                b=(f"{name} passed a note to Lee. Who received it?",
                   f"{name} exchanged a card with Lee. Who accepted the object?",
                   f"A gift left {name} for Lee. Identify the recipient.")[i%3]
            for label,txt in ((A,a),(B,b)):
                yield f"typing-{i}-{label}-{y}",split,label,y,txt

# Disjoint authored native training and held case inventory. Each A/B class has
# a native multi-BPE teacher answer (not supplied to the category router).
# B tests new scenes, not learned lookup of participants.
CASES=(
 ("A","train",1,"An alarm sounds at the boiler. Report the status.","caution is needed"),
 ("A","train",-1,"A routine reading appears at the turbine. Report the status.","routine is fine"),
 ("A","held",1,"The monitor signals alarm. Identify the condition.","caution is needed"),
 ("A","held",-1,"The scanner shows normal readings. Identify the condition.","routine is fine"),
 ("B","train",1,"Nora passed a parcel to Sam. Who gave it?","sender is first"),
 ("B","train",-1,"Nora passed a parcel to Sam. Who received it?","receiver is second"),
 ("B","held",1,"A gift left Alba for Ken. Identify the giver.","sender is first"),
 ("B","held",-1,"A gift left Alba for Ken. Identify the recipient.","receiver is second"),
)
UNKNOWN=("The river flows beside a stone house.","The light is not a warning.")

def vector(core,txt):
    # Actual stock VSA-BPE sensory vector; input-only, no answer IDs.
    x=core.compute_stimulus_vec64(core.encode_text(txt)).detach().float().cpu().contiguous().numpy()
    if x.shape!=(64,) or not np.isfinite(x).all():raise RuntimeError("actual native query vector")
    return View("sensor",tuple(float(v) for v in x))
def packet(core,txt):
    return Packet("native-input",sha256(txt.encode()).hexdigest(),(View("text",(txt,)),vector(core,txt)))

def canon(core,txt):
    ids=core.encode_text(txt);out=core.decode_tokens(ids).strip()
    if core.encode_text(out)!=ids:raise ValueError("nonreversible source")
    return out

def make_inputs(core):
    recs=[];seen=set()
    for key,split,label,y,txt in annotation_texts():
        t=canon(core,txt)
        if t in seen:raise ValueError("duplicate annotation raw")
        seen.add(t)
        labels=((label,y),)
        if split=="cal":labels+=((B if label==A else A,0),)
        for v in packet(core,t).views:
            recs.append(Record(key+"/"+v.kind,key,0,split,v,labels))
    model=TypingCore(recs)
    cases=[];packets={}
    for i,(fam,split,y,txt,answer) in enumerate(CASES):
        t=canon(core,txt)
        if t in seen or t in packets:raise RuntimeError("source cross-split duplicate")
        ids=core.encode_text(answer)
        if not 3<=len(ids)<=4 or core.eos_token_id in ids:raise RuntimeError("expected real multi-BPE answer: "+answer)
        packets[t]=packet(core,t)
        cases.append(dict(id=f"{fam}-{split}-{y}",family=fam,split=split,y=y,
                          prompt=t,answer=answer,targets=ids))
    for txt in UNKNOWN:
        t=canon(core,txt);packets[t]=packet(core,t)
    receipts={t:model.predict(p) for t,p in packets.items()}
    return model,packets,receipts,cases

def reduce_branch(binding,prompt,receipt):
    # All actual branch calls are observed. Raw per-tick records are hashed;
    # means/counts preserve branch-specific physical effect and duty.
    rr=binding.receipts
    if not rr:return dict(prompt=prompt,status="no_branch_calls",profile=receipt,mode=binding.mode)
    arr=lambda k:np.array([r[k] for r in rr],float)
    shifts=arr("shift")
    report=dict(prompt=prompt,status="candidate_applied" if np.any(shifts!=0) else
            "stock" if binding.mode=="stock" else "no_grant" if not binding.grant else "unknown_or_silent",
            profile=receipt,mode=binding.mode,grant=binding.grant,calls=len(rr),
            channels_used=(np.abs(shifts)>1e-8).sum(0).tolist(),
            shift_l1=float(np.abs(shifts).sum()),shift_l2_sum=float(np.square(shifts).sum()),
            mean_shift=shifts.mean(0).tolist(),mean_voltage=arr("voltage").mean(0).tolist(),
            mean_plateau=arr("plateau").mean(0).tolist(),mean_drive=arr("drive").mean(0).tolist(),
            mean_raw=arr("raw").mean(0).tolist(),mean_soma=float(np.mean([r["somatic_mean"] for r in rr])),
            owner_calls={str(i):sum(r["owner"]==i for r in rr) for i in range(len(binding.owners))},
            first_trace_withheld=all(r["prior_trace"]==0 for r in [next(r for r in rr if r["owner"]==i) for i in set(r["owner"] for r in rr)]),
            trace_sha256=digest(rr))
    return report

@contextlib.contextmanager
def route_context(core,model,packets,receipts,adapter,mode,records,*,grant=True):
    # Scope is the actual prepared prompt; no response IDs, no logit access.
    # All original owner calls, native causal physiology, and local credit stay.
    names=("_prepare_language_query","_language_token_components")
    originals={n:getattr(core,n) for n in names}
    prior={n:(n in vars(core),vars(core).get(n)) for n in names}
    active=None;sessions=[]
    owners=tuple(c.dendrite for c in core.moe_cortex.columns)
    def prepare(prompt,*args,**kwargs):
        nonlocal active
        txt=prompt.strip()
        bound=adapter["profiles"].get(txt)
        src=adapter["compiler"].sources.get(txt)
        valid=(bound is not None and src is not None and src.packet_pin==packets[txt].pin and
                  bound[0].source_pin==src.pin and bound[0].model_pin==digest([model.pin,adapter["compiler"].atlas.pin]))
        if valid:profile,receipt=bound
        else:profile=BranchProfile("0"*64,"0"*64,(0.,)*7,(False,)*7);receipt={"status":"unbound_or_stale"}
        active=BranchBinding(owners,profile,mode=mode,grant=grant,max_mv=6.)
        sessions.append((txt,active,receipt))
        with active.activate():return originals[names[0]](prompt,*args,**kwargs)
    def token(*args,**kwargs):
        if active is None:return originals[names[1]](*args,**kwargs)
        with active.activate():return originals[names[1]](*args,**kwargs)
    setattr(core,names[0],prepare);setattr(core,names[1],token)
    try:yield
    finally:
        for name,(had,p) in prior.items():
            if had:setattr(core,name,p)
            else:delattr(core,name)
        for txt,b,r in sessions:records.append(reduce_branch(b,txt,r))

def state_digest(core):
    return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))

def restore(core,snapshot,expected):
    core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False)
    actual=state_digest(core)
    if actual!=expected:raise RuntimeError("same-owner exact rollback failed: "+actual+" != "+expected)

def flags(core,learning):
    core.learning_enabled=learning;core.life.learning_enabled=learning;core.spiking_language_loop.learning_enabled=learning
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False

def summary(train):
    keep=("pairs","tokens_trained","response_tokens_trained","eos_targets_trained","spiking_token_updates",
          "spiking_feature_nonzero_tokens","spiking_neural_spike_tokens","spiking_zonal_event_tokens",
          "spiking_mesh_winner_tokens","spiking_eventless_tokens","spiking_readout_update_norm_sum",
          "spiking_readout_applied_delta_norm_sum","synaptic_mesh_update_norm_sum","physiology_blocked_pairs",
          "spiking_mesh_vector_encoder_applied_delta_norm_sum","spiking_temporal_encoder_applied_delta_norm_sum",
          "pair_training_status_counts","chemistry_actuation")
    return {k:train[k] for k in keep if k in train}

def emit(fp,row):
    fp.write(json.dumps(row,ensure_ascii=False,sort_keys=True,allow_nan=False)+"\n");fp.flush()

def run(seed,device,assets,fp,modes,rounds,max_time):
    start=time.monotonic();torch.set_num_threads(1);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
    if device=="cuda":
        if not torch.cuda.is_available():raise RuntimeError("CUDA requested but unavailable; no CPU fallback")
        torch.cuda.manual_seed_all(seed)
    if runtime_package_sha256(ROOT)!=RUNTIME:raise RuntimeError("native package pin mismatch")
    if any(sha256((assets/"data"/"gpt2"/p).read_bytes()).hexdigest()!=h for p,h in ASSETS.items()):
        raise RuntimeError("BPE asset pin mismatch")
    core=Flat(assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
    try:
        # Original native decoder with complete vocabulary. Initialization and
        # input chart preparation happen once before matched-arm snapshots.
        loop=core.spiking_language_loop
        loop.ensure_tokens(list(range(50257)))
        if tuple(loop.token_ids)!=tuple(range(50257)) or loop.w_projector.shape[1]!=50257 or set(core._id_to_token_raw)!=set(range(50257)):
            raise RuntimeError("not full original GPT-2 competition")
        core.to(device)
        if loop.w_projector.device.type!=device or core.moe_cortex.w_router.device.type!=device:
            raise RuntimeError("native owner left on wrong device")
        model,packets,receipts,cases=make_inputs(core)
        compiler=Compiler(model,core,packets)
        profiles={txt:compiler.compile(txt) for txt in packets}
        adapter={"compiler":compiler,"profiles":profiles}
        core.life.cfg.language_full_window=True
        core.life.cfg.ticks_per_token=4
        core.life.cfg.validate_controls()
        flags(core,False)
        base=core.export_runtime_state();base_sha=state_digest(core)
        data=[dict(case=c["id"],expected_sign=c["y"],label=A if c["family"]=="A" else B,
            prediction=receipts[c["prompt"]].cells[LABELS.index(A if c["family"]=="A" else B)].status,
            category_cells={l:receipts[c["prompt"]].cells[LABELS.index(l)].status for l in LABEL_PAIR}) for c in cases]
        emit(fp,dict(stage="start",seed=seed,device=device,torch=torch.__version__,cuda_name=torch.cuda.get_device_name(0) if device=="cuda" else None,
            native_runtime=RUNTIME,bpe=ASSETS,shape=[2,128],vocab=50257,
            owner_sha=base_sha,typing_pin=model.pin,typing_widths={str(k):v.width for k,v in model._channels.items()},
            typing_cases=data,branch_profiles={t:v[1] if v is not None else None for t,v in profiles.items()},cases=cases,rounds=rounds,fixed_dwell=4,content_first=True,source_sha=sha256(Path(__file__).read_bytes()).hexdigest()))
        n_total_ticks=0
        def guard():
            if time.monotonic()-start>max_time:raise TimeoutError("native experiment wall budget")
        def evaluate(mode,stage,subset,records,grant=True):
            flags(core,False);before=state_digest(core);rows=[]
            inv=[GenerationCase(c["id"],c["family"]+"-"+c["split"],c["prompt"],(c["answer"],)) for c in subset]
            with route_context(core,model,packets,receipts,adapter,mode,records,grant=grant):
                # Full native free greedy rollout; runner independently verifies
                # score argmax, EOS, physical frames and same-owner rollback.
                out=run_native_generation_probe(core,inv,max_tokens=5,max_physical_ticks=512*len(inv),
                     max_seconds=max(5.,max_time-(time.monotonic()-start)),
                     mesh_recovery_extra_windows=1,release_adaptation=True)
            after=state_digest(core)
            if before!=after:raise RuntimeError("evaluation mutated source state")
            guard()
            emit(fp,dict(stage=stage,mode=mode,seed=seed,device=device,owner_sha=after,
                        route_records=records.copy(),report=out))
            records.clear()
            return out
        for mode in modes:
            guard();restore(core,base,base_sha);routes=[]
            # Baseline on a fixed known and held A input. Keep actual raw output.
            initial=evaluate(mode,"before_A",[cases[0]],routes)
            for fam in ("A","B"):
                subset=[c for c in cases if c["family"]==fam and c["split"]=="train"]
                pairs=[TokenizedDialogPair("hmce2-controlled-native-"+c["id"],
                              core.encode_text(c["prompt"]),c["targets"],1.,"train") for c in subset]
                flags(core,True)
                w0=data_sha256(loop.w_projector);tick0=int(core.chemistry.tick)
                training=[]
                with route_context(core,model,packets,receipts,adapter,mode,routes):
                    for i in range(rounds):
                        # Explicit nonfinal/open-window exposure before final lesson.
                        # Native trainer sees only content during warmup; final
                        # replay is unchanged and owns native EOS.
                        for j,batch in enumerate(([replace(p,response_ids=p.response_ids[:2],is_final=False) for p in pairs],pairs)):
                            r=core.train_wave_with_neuromodulator_reward(batch,
                                wave_idx=2*i+j+1+(0 if fam=="A" else 2*rounds),training_modules=["spiking"])
                            training.append(dict(curriculum="content_open" if j==0 else "final",**summary(r)));guard()
                ticks=int(core.chemistry.tick)-tick0;n_total_ticks+=ticks
                emit(fp,dict(stage="train_"+fam,mode=mode,seed=seed,device=device,ticks=ticks,
                    initial_W=w0,final_W=data_sha256(loop.w_projector),routes=routes.copy(),training=training,
                    chemistry_tick=int(core.chemistry.tick),chemistry={"ATP":float(core.chemistry.s.atp),"ACh":float(core.chemistry.s.ach),"DA":float(core.chemistry.s.da)} if hasattr(core.chemistry.s,"atp") else {"ACh":float(core.chemistry.s.ach),"DA":float(core.chemistry.s.da)}))
                routes.clear();flags(core,False)
                evaluate(mode,"after_"+fam,[c for c in cases if c["family"]=="A" or fam=="B"],routes)
            # No-grant is tested on exact same owner and input as stock, not a
            # different initialization or arm. Raw outputs and state hashes.
            evaluate("stock","fallback_stock",[cases[0]],routes)
            evaluate(mode,"fallback_no_grant",[cases[0]],routes,grant=False)
            restore(core,base,base_sha);emit(fp,dict(stage="arm_restored",mode=mode,seed=seed,owner=base_sha))
        emit(fp,dict(stage="complete",seed=seed,device=device,owner=base_sha,training_ticks=n_total_ticks,
                     seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                     release_permitted=False))
    finally:core.close()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--assets",type=Path,default=ROOT)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    p.add_argument("--modes",nargs="+",choices=MODES,default=list(MODES))
    p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--max-seconds",type=float,default=480.)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    if not 1<=a.rounds<=4 or len(set(a.seeds))!=len(a.seeds):raise ValueError("bounded preregistered protocol")
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    with a.out.open("x",encoding="utf-8") as fp:
        for seed in a.seeds:run(seed,a.device,a.assets,fp,a.modes,a.rounds,a.max_seconds)

if __name__=="__main__":main()
