#!/usr/bin/env python3
"""Wave 5 matched native experiment, shared BPE, mixed lengths and frozen factors."""
from __future__ import annotations
import argparse,contextlib,itertools,json,sys
from pathlib import Path
from hashlib import sha256
import torch
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"wave4"),str(HERE.parent/"wave3"),str(HERE.parent/"wave2")]
import native_credit as w4
import native_dendritic as w3
from evidence import digest
from dataclasses import replace
from ziwago.core.dendritic_binding import BranchBinding,BranchProfile
from ziwago.core.spatiotemporal_credit import LocalCredit
from ziwago.core.sequence_attractor import SequenceFrame,ContrastBinding,NativeEligibility,PhaseCredit,role_index,STATE
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import data_sha256

# No disjoint-lexicon convenience: shared " is" across classes, one longer
# answer. At the same observed position 3, some targets are EOS, one content.
REPL={"caution is needed":"caution is needed","routine is fine":"routine is fine",
      "sender is first":"sender is first","receiver is second":"the receiver is second"}
EXTRA=(("B-held2-1",1,"Mira exchanged a card with Ian. Who initiated the action?","sender is first"),
       ("B-held2--1",-1,"Mira exchanged a card with Ian. Who accepted the object?","the receiver is second"))
ORIGINAL_INPUTS=w3.make_inputs
def inputs(core):
    model,packets,receipts,cases=ORIGINAL_INPUTS(core)
    for key,y,txt,answer in EXTRA:
        t=w3.canon(core,txt)
        if t in packets:raise ValueError("duplicate held scene")
        p=w3.packet(core,t);packets[t]=p;receipts[t]=model.predict(p)
        cases.append(dict(id=key,family="B",split="held",y=y,prompt=t,answer=answer,targets=core.encode_text(answer)))
    lengths={len(c["targets"]) for c in cases}
    ids=[set(c["targets"]) for c in cases if c["split"]=="train"]
    if lengths!={3,4} or not any(a&b for a,b in itertools.combinations(ids,2)):
        raise ValueError(f"shared BPE and mixed closure positions required: {lengths}")
    return model,packets,receipts,cases

ARM={}
MODE=None
DIAGNOSTIC=None
CONTRAST_OVERRIDE=None
FACTOR="full"

def arm(core,mode):
    if mode not in ("wave4","frame"):return None
    if mode not in ARM:
        ARM[mode]=(w4.Retention(tuple(c.dendrite for c in core.moe_cortex.columns)),{})
    return ARM[mode]

@contextlib.contextmanager
def route_context(core,model,packets,receipts,adapter,mode,records,*,grant=True):
    global MODE
    prev_mode=MODE;MODE=mode
    names=("_prepare_language_query","_language_token_components")
    originals={n:getattr(core,n) for n in names}
    prior={n:(n in vars(core),vars(core).get(n)) for n in names}
    loop=core.spiking_language_loop
    old_learn=loop.learn;learn_prior=("learn" in vars(loop),vars(loop).get("learn"))
    owners=tuple(c.dendrite for c in core.moe_cortex.columns)
    legacy=arm(core,mode)
    active=None;sessions=[];pending=None;query_trace={};query=None;memory=None

    def prepare(prompt,*args,**kwargs):
        nonlocal active,query_trace,pending,query,memory
        txt=prompt.strip();bound=adapter["profiles"].get(txt);src=adapter["compiler"].sources.get(txt)
        valid=(bound is not None and src is not None and src.packet_pin==packets[txt].pin and
               bound[0].source_pin==src.pin and bound[0].model_pin==digest([model.pin,adapter["compiler"].atlas.pin]))
        if valid:profile,receipt=bound
        else:profile=BranchProfile("0"*64,"0"*64,(0.,)*7,(False,)*7);receipt={"status":"unbound_or_stale"}
        query=(args[0] if args else kwargs["q_raw"]).detach().float().reshape(-1).clone()
        if query.shape!=(64,) or not bool(torch.isfinite(query).all()):raise ValueError("actual query vector")
        if mode=="full" and grant:
            cm,ad=CONTRAST_OVERRIDE if CONTRAST_OVERRIDE is not None else ("balance",True)
            active=ContrastBinding(owners,profile,mode="typed",grant=True,max_mv=6.,
                                   contrast_mode=cm,adaptive=ad)
            memory=NativeEligibility(loop,owners,profile)
            recalled=memory.recall(active,query,allow=FACTOR!="D7_off")
        else:
            active=BranchBinding(owners,profile,mode="stock" if mode=="stock" else "typed",grant=grant,max_mv=6.)
            memory=None
            recalled="exact" if legacy is not None and legacy[0].recall(active) else "withheld"
        row=dict(prompt=txt,mode=mode,retained_context=recalled,role=role_index(profile),diagnostic=DIAGNOSTIC,
                 factor=FACTOR,contrast=CONTRAST_OVERRIDE,credit=[],forward=[])
        sessions.append((txt,active,receipt,row))
        with active.activate():result=originals[names[0]](prompt,*args,**kwargs)
        query_trace={i:active.trace[i] for i in {r["owner"] for r in active.receipts}};pending=None
        return result

    def token(*args,**kwargs):
        nonlocal pending
        if active is None:return originals[names[1]](*args,**kwargs)
        pos=int(args[2] if len(args)>2 else kwargs["pos"])
        frame=SequenceFrame(loop,active.profile,pos,grant and mode in ("frame","full"))
        start=len(active.receipts)
        with active.activate(),frame.activate():result=originals[names[1]](*args,**kwargs)
        components,out,l5,ids=result
        scores=components.get("mesh_decoder",components.get("spiking"))
        learning=bool(kwargs.get("cortical_learning",False));pending=(out,pos,frame)
        if DIAGNOSTIC is not None and not learning:
            s=w4.signature(active,start,out,loop,scores,pos,learning)
            s["read_features"]=w4.vector(frame.transform(loop.last_features))
            sessions[-1][3]["forward"].append(s)
        return result

    def learn(out,target,*args,**kwargs):
        if active is None or pending is None or pending[0] is not out or mode=="stock" or not grant:
            return old_learn(out,target,*args,**kwargs)
        pos,frame=pending[1:];closure=int(target)==core.eos_token_id;audit=[]
        if mode=="full":
            policy=PhaseCredit(loop,owners,mode="causal",grant=True,profile=active.profile,
                position=pos,closure=closure,prototypes={},report=audit,frame=frame,memory=memory,factor=FACTOR)
        else:
            policy=LocalCredit(loop,owners,mode="causal",grant=True,profile=active.profile,
                position=pos,closure=closure,prototypes=legacy[1],report=audit)
        old=[(t.w_syn.clone(),t.w_apical_gate.clone()) for t in owners]
        with frame.activate(),policy.activate():result=old_learn(out,target,*args,**kwargs)
        retained=False
        if result.get("updated"):
            if mode=="full" and policy.observed_read is not None:
                retained=memory.commit(frame=frame,phase=policy.phase,read=policy.observed_read,query=query,trace=query_trace)
            elif legacy is not None and pos==0 and not closure:retained=legacy[0].commit(active,query_trace)
        sessions[-1][3]["credit"].append(dict(position=pos,phase=("closure" if closure else "onset" if pos==0 else "content"),
            updated=bool(result.get("updated")),skip=result.get("skip_reason"),receivers=audit,retained=retained,
            applied_basal=[float((t.w_syn-w).norm()) for t,(w,g) in zip(owners,old)],
            applied_apical=[float((t.w_apical_gate-g).norm()) for t,(w,g) in zip(owners,old)],
            native_mesh_norm=float(result.get("mesh_update_norm",0.)),native_readout_norm=float(result.get("readout_applied_delta_norm",0.))))
        return result

    setattr(core,names[0],prepare);setattr(core,names[1],token);setattr(loop,"learn",learn)
    try:yield
    finally:
        if learn_prior[0]:setattr(loop,"learn",learn_prior[1])
        else:delattr(loop,"learn")
        for name,(had,p) in prior.items():
            if had:setattr(core,name,p)
            else:delattr(core,name)
        for txt,b,r,row in sessions:
            if isinstance(b,ContrastBinding):
                row["contrast_audit"]=b.contrast_audit
                row["threshold_audit"]=b.threshold_audit
            records.append(dict(**w3.reduce_branch(b,txt,r),wave5=row))
        MODE=prev_mode

NATIVE_PROBE=w3.run_native_generation_probe
def probe(core,inv,**kwargs):
    global DIAGNOSTIC,CONTRAST_OVERRIDE,FACTOR
    out=NATIVE_PROBE(core,inv,**kwargs)
    if len(inv)!=10 or MODE!="full":return out
    # Frozen same owner factorial at the actual acquired B state. The same
    # known B scene role prompts, same native input/prefix, identical weights
    # and initial chemistry. Only explicit contrast, threshold and ALIF release.
    snapshot=core.export_runtime_state();expected=w3.state_digest(core)
    panel=[c for c in inv if c.case_id in ("B-train-1","B-train--1")]
    variants=list(itertools.product(("off","balance"),(False,True),(False,True)))+[("center",False,True)]
    audits=[];factor_results=[]
    for cm,ad,release in variants:
        for case in panel:
            DIAGNOSTIC=f"contrast:{cm}:{int(ad)}:{int(release)}"
            CONTRAST_OVERRIDE=(cm,ad)
            try:
                with core.evaluation_context():
                    if release:core.moe_cortex.release_fast_spike_adaptation()
                    q=core.compute_stimulus_vec64(core.encode_text(case.prompt))
                    q,poles,_=core._prepare_language_query(case.prompt,q,use_ngrams=core.use_ngrams,fast=True,
                                                            hippocampal_learning_override=False)
                    q=core._decoder_query(q,poles)
                    _,o,_,_=core._language_token_components(q,[],0,cortical_learning=False,
                        hippocampal_learning=False,include_auxiliary_heads=False,mesh_recovery_extra_windows=1)
                    audits.append(dict(case=case.case_id,contrast=cm,adaptive=ad,release=release,
                        ticks=[f.tick_id for f in o.zone_event_frames],winners=core.spiking_language_loop.last_mesh_winner_count))
            finally:
                DIAGNOSTIC=None;CONTRAST_OVERRIDE=None;w3.restore(core,snapshot,expected)
    # Isolate each teaching receiver on an already observed A source with a
    # real native final lesson. Every arm begins from the same exact B owner.
    case=next(c for c in inv if c.case_id=="A-train-1")
    pair=TokenizedDialogPair("hmce5-frozen-factor",core.encode_text(case.prompt),
                            core.encode_text(case.accepted[0]),1.,"train")
    for factor in ("full","mesh_off","basal_off","readout_off","D7_off"):
        DIAGNOSTIC="factor:"+factor;FACTOR=factor
        try:
            w3.flags(core,True)
            t0=int(core.chemistry.tick)
            r=core.train_wave_with_neuromodulator_reward([pair],wave_idx=99,training_modules=["spiking"])
            factor_results.append(dict(factor=factor,ticks=int(core.chemistry.tick)-t0,
                training=w3.summary(r),post_owner=w3.state_digest(core)))
        finally:
            DIAGNOSTIC=None;FACTOR="full";w3.restore(core,snapshot,expected)
    out["wave5_frozen_contrast"]=audits;out["wave5_frozen_credit_factors"]=factor_results
    return out

ORIG_EMIT=w3.emit
def emit(fp,row):
    if row["stage"]=="arm_restored":ARM.pop(row.get("mode"),None)
    if row["stage"]=="start":row["wave5_runner_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    ORIG_EMIT(fp,row)
    if row["stage"] in ("start","before_A","train_A","after_A","train_B","after_B","arm_restored","complete"):
        print(row["seed"],row.get("mode",""),row["stage"],flush=True)

RUNTIME=("003a085b4991901acf1adcf17ad90efb8e6b8892c0844030ba277f76455ae033",236)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    p.add_argument("--modes",nargs="+",choices=("wave4","frame","full"),default=["full","frame","wave4"])
    a=p.parse_args()
    w3.CASES=tuple((*x[:-1],REPL[x[-1]]) for x in w3.CASES)
    w3.make_inputs=inputs;w3.route_context=route_context;w3.emit=emit;w3.run_native_generation_probe=probe;w3.RUNTIME=RUNTIME
    with a.out.open("x",encoding="utf-8") as f:
        for seed in a.seeds:
            ARM.clear()
            w3.run(seed,"cpu",w3.ROOT,f,a.modes,1,850.)
if __name__=="__main__":main()
