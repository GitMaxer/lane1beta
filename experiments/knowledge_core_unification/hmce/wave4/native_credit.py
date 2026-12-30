#!/usr/bin/env python3
"""Wave 4 matched native CPU arms. Real full-vocab Flat, no checkpoint."""
from __future__ import annotations
import argparse,contextlib,json,sys
from pathlib import Path
from hashlib import sha256
import torch
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE.parent/"wave3"),str(HERE.parent/"wave2")]
import native_dendritic as w3
from balanced_acquisition import REPL,qualified
from ziwago.core.dendritic_binding import BranchBinding,BranchProfile
from ziwago.core.spatiotemporal_credit import LocalCredit
from ziwago.organism.trainer_handoff import data_sha256
from evidence import digest

# Arm-local, bounded experimental memory; no output tokens or answer text.
# All instances are discarded on stock-owner restoration.
class Retention:
    def __init__(self, owners):
        self.owners=tuple(owners);self.entries={}
    def recall(self, binding):
        if not binding.grant or binding.mode=="stock" or not binding.profile.known[6]:
            return False
        key=(binding.profile.source_pin,binding.profile.model_pin)
        row=self.entries.get(key)
        if row is None or len(self.owners)!=len(binding.owners) or any(a is not b for a,b in zip(self.owners,binding.owners)):
            return False
        binding.trace.update({i:min(.5,v) for i,v in row.items()})
        return True
    def commit(self, binding, query_trace):
        if (not binding.grant or not binding.profile.known[6] or not any(query_trace.values())
                or len(self.owners)!=len(binding.owners) or any(a is not b for a,b in zip(self.owners,binding.owners))):
            return False
        key=(binding.profile.source_pin,binding.profile.model_pin)
        if key not in self.entries and len(self.entries)>=32:return False
        self.entries[key]={i:float(v) for i,v in query_trace.items()}
        return True

def vector(t):
    return t.detach().float().reshape(-1).cpu().tolist()

def signature(binding, start, out, loop, scores, pos, learning):
    rr=binding.receipts[start:]
    # Actual formal L5 if available; explicitly preserve legacy deep signal.
    formal=getattr(out,"combined_formal_l5_drive",None)
    events=out.zone_event_frames
    mesh=loop.last_mesh_population_ticks.detach().float()
    f=loop.last_features.detach().float()
    top=scores.detach().float().topk(3)
    branch=(np.array([r["drive"] for r in rr]).mean(0).tolist() if rr else [0.]*7)
    plateaus=(np.array([r["plateau"] for r in rr]).mean(0).tolist() if rr else [0.]*7)
    raw=(np.array([r["raw"] for r in rr]).mean(0).tolist() if rr else [0.]*7)
    return dict(pos=int(pos),learning=bool(learning),ticks=[x.tick_id for x in events],
                D_drive=branch,D_plateau=plateaus,D_raw=raw,
                formal_l5=None if formal is None else vector(formal),
                deep_l5_l6=vector(out.combined_l5_drive),
                mesh=vector(mesh.mean(0)),features=vector(f),
                winners=int(loop.last_mesh_winner_count),top_ids=top.indices.cpu().tolist(),
                top_scores=top.values.cpu().tolist(),
                chemistry=[dict(tick=x.tick_id,global_state=dict(x.chemistry.global_state),
                                zone_state=x.chemistry.zone_state.detach().cpu().tolist())
                           for x in events if x.chemistry is not None])

# Independent arms; stock and typed keep all original Wave 3 rules.
ARM={}
DIAGNOSTIC=None
def get_arm(core,mode):
    if mode not in ("causal","sham"):return None
    if mode not in ARM:
        ARM[mode]=(Retention(tuple(c.dendrite for c in core.moe_cortex.columns)),{})
    return ARM[mode]

@contextlib.contextmanager
def route_context(core,model,packets,receipts,adapter,mode,records,*,grant=True):
    names=("_prepare_language_query","_language_token_components")
    originals={n:getattr(core,n) for n in names}
    prior={n:(n in vars(core),vars(core).get(n)) for n in names}
    loop=core.spiking_language_loop
    old_learn=loop.learn;learn_prior=("learn" in vars(loop),vars(loop).get("learn"))
    owners=tuple(c.dendrite for c in core.moe_cortex.columns)
    arm=get_arm(core,mode)
    ledger,prototypes=arm if arm is not None else (Retention(owners),{})
    active=None;sessions=[];pending=None;query_trace={};recalled=False

    def prepare(prompt,*args,**kwargs):
        nonlocal active,query_trace,recalled,pending
        txt=prompt.strip()
        bound=adapter["profiles"].get(txt)
        src=adapter["compiler"].sources.get(txt)
        valid=(bound is not None and src is not None and src.packet_pin==packets[txt].pin and
               bound[0].source_pin==src.pin and
               bound[0].model_pin==digest([model.pin,adapter["compiler"].atlas.pin]))
        if valid:profile,receipt=bound
        else:profile=BranchProfile("0"*64,"0"*64,(0.,)*7,(False,)*7);receipt={"status":"unbound_or_stale"}
        active=BranchBinding(owners,profile,mode="stock" if mode=="stock" else "typed",
                             grant=grant,max_mv=6.)
        recalled=ledger.recall(active) if arm is not None and DIAGNOSTIC!="no_retained_D7" else False
        row=dict(prompt=txt,mode=mode,retained_context_recalled=recalled,
                 ledger_entries=len(ledger.entries),diagnostic=DIAGNOSTIC,forward=[],credit=[])
        sessions.append((txt,active,receipt,row))
        with active.activate():result=originals[names[0]](prompt,*args,**kwargs)
        query_trace={i:active.trace[i] for i in {r["owner"] for r in active.receipts}};pending=None
        return result

    def token(*args,**kwargs):
        nonlocal pending
        if active is None:return originals[names[1]](*args,**kwargs)
        start=len(active.receipts)
        with active.activate():result=originals[names[1]](*args,**kwargs)
        pos=int(args[2] if len(args)>2 else kwargs["pos"])
        components,out,l5,ids=result
        scores=components.get("mesh_decoder",components.get("spiking"))
        learning=bool(kwargs.get("cortical_learning",False))
        pending=(out,pos)
        # Native readout logits are inspected only after native forward; no
        # route/credit selector receives a score or reference from diagnostics.
        row=sessions[-1][3]
        if not learning and DIAGNOSTIC is not None:
            row["forward"].append(signature(active,start,out,loop,scores,pos,learning))
        return result

    def learn(out,target,*args,**kwargs):
        if active is None or pending is None or pending[0] is not out or arm is None or not grant:
            return old_learn(out,target,*args,**kwargs)
        pos=pending[1]; closure=int(target)==core.eos_token_id
        audit=[]
        policy=LocalCredit(loop,owners,mode=mode,grant=grant,profile=active.profile,
                           position=pos,closure=closure,prototypes=prototypes,report=audit)
        old=[(t.w_syn.clone(),t.w_apical_gate.clone()) for t in owners]
        with policy.activate():result=old_learn(out,target,*args,**kwargs)
        retained=False
        if result.get("updated") and pos==0 and not closure:
            retained=ledger.commit(active,query_trace)
        sessions[-1][3]["credit"].append(dict(position=pos,phase=("closure" if closure else "onset" if pos==0 else "content"),
            updated=bool(result.get("updated")),skip=result.get("skip_reason"),receivers=audit,
            retained_query=retained,applied_basal=[float((t.w_syn-w).norm()) for t,(w,g) in zip(owners,old)],
            applied_apical=[float((t.w_apical_gate-g).norm()) for t,(w,g) in zip(owners,old)],
            native_mesh_norm=float(result.get("mesh_update_norm",0.)),
            native_readout_norm=float(result.get("readout_applied_delta_norm",0.))))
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
            records.append(dict(**w3.reduce_branch(b,txt,r),wave4=row))

ORIG_EMIT=w3.emit
def emit(fp,row):
    if row["stage"]=="arm_restored":
        ARM.pop(row["mode"],None)
    if row["stage"]=="start":row["wave4_runner_sha256"]=sha256(Path(__file__).read_bytes()).hexdigest()
    ORIG_EMIT(fp,row)
    if row["stage"] in ("start","before_A","train_A","after_A","train_B","after_B","arm_restored","complete"):
        print(row["seed"],row.get("mode",""),row["stage"],flush=True)

# Explicit frozen teacher-prefix diagnostic only after B: same scene, two
# requested roles, each evaluated with shared fixed prefixes. Not acquisition.
NATIVE_PROBE=w3.run_native_generation_probe
def probe(core,inv,**kwargs):
    global DIAGNOSTIC
    out=NATIVE_PROBE(core,inv,**kwargs)
    if len(inv)==8:
        # Explicit full snapshot for the direct diagnostic: production free
        # generation has its own verified evaluation path, but direct query
        # preparation can hydrate additional runtime caches.
        snapshot=core.export_runtime_state()
        expected=w3.state_digest(core)
        fixed=core.encode_text("the same")
        if len(fixed)!=2:raise ValueError("fixed diagnostic prefix not two BPE")
        def observe(case,kind,positions):
            global DIAGNOSTIC
            DIAGNOSTIC=kind
            try:
                with core.evaluation_context():
                    q=core.compute_stimulus_vec64(core.encode_text(case.prompt))
                    q,poles,_=core._prepare_language_query(case.prompt,q,use_ngrams=core.use_ngrams,fast=True,
                                                           hippocampal_learning_override=False)
                    q=core._decoder_query(q,poles)
                    for pos in positions:
                        core._language_token_components(q,fixed[:pos],pos,cortical_learning=False,
                            hippocampal_learning=False,include_auxiliary_heads=False,mesh_recovery_extra_windows=1)
            finally:
                DIAGNOSTIC=None
                w3.restore(core,snapshot,expected)
        for case in inv:
            if case.family_id.startswith("B-"):
                observe(case,"shared_prefix",range(3))
        # Same exact trained owner and source; remove only prior-occurrence
        # trace. The native within-occurrence path and all other channels stay.
        if ARM:
            case=next(c for c in inv if c.case_id=="B-train-1")
            observe(case,"no_retained_D7",range(1))
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317])
    p.add_argument("--modes",nargs="+",choices=("stock","typed","causal","sham"),default=["stock","typed","causal","sham"])
    a=p.parse_args()
    w3.CASES=tuple((*x[:-1],REPL[x[-1]]) for x in w3.CASES)
    w3.make_inputs=qualified
    w3.route_context=route_context;w3.emit=emit;w3.run_native_generation_probe=probe
    # Pin the exact Wave 4 runtime. Do not silently accept a modified package.
    w3.RUNTIME=RUNTIME
    with a.out.open("x",encoding="utf-8") as f:
        for seed in a.seeds:
            ARM.clear()
            w3.run(seed,"cpu",w3.ROOT,f,a.modes,1,650.)

RUNTIME=("01e39c6a32bfd2c6a6854fe90ddd1a1a0a1e670cec609f15be5cf1d346152a8a",235)
if __name__=="__main__":main()
