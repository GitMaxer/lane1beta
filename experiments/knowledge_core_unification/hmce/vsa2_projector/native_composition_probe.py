"""Actual Flat input-source factorial intervention and bounded physical diagnostic.

Ordered clause composition with novel nouns by partition. Interventions are
on authored text inputs only, not causal observations of the external world.
"""
from __future__ import annotations
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from .native_probe import ASSETS
from .native_morph_probe import _feature
from .contextual import sequence_views
from .composition import Frame,Signature,Quartet,learn,held_report,rows
from .semantic_atlas import _sha
from .native_intrinsic_probe import _receipt

POOLS=(
    ("boiler","winch","elevator","radiator","switchboard","compressor","gate","circuit","turbine","furnace","rail","valve"),
    ("crane","generator","pump","silo","filter","drill","engine","hose","pulley","gear","switch","pipe"),
    ("conveyor","bridge","scanner","battery","cooler","fan","hoist","loom","motor","cable","sensor","lever"),
    ("tractor","wagon","ferry","shutter","locker","latch","hammer","press","grinder","mixer","oven","fountain"),
)
ADJ=("small","large","old","new")
COUNTS=(48,24,24,36)

def acquire(core):
    out={arm:[[],[],[],[]] for arm in ("stock64","ordered64")}
    sig={}
    for arm in out:
        ns="native-input/"+arm
        frames=[Frame(ns,i,1,_sha([ns,i,"source-view-only"])) for i in range(1,4)]
        sig[arm]=Signature(*frames,"authored-factorial-input/v1","ordered-clause-join")
    seen=set();receipt=sha256();tokens_total=0
    def read(text):
        nonlocal tokens_total
        h=sha256(text.encode()).hexdigest()
        if h in seen:raise RuntimeError("repeated source")
        seen.add(h);ids=core.encode_text(text);tokens_total+=len(ids)
        x=core.compute_stimulus_vec64(ids).detach().float().cpu().contiguous().numpy()
        token=np.stack([core.get_vec64(t).detach().float().cpu().contiguous().numpy() for t in ids])
        views=sequence_views(x,token)
        receipt.update(bytes.fromhex(h));receipt.update(x.astype("<f4").tobytes());receipt.update(token.astype("<f4").tobytes())
        return h,{arm:_feature(views,arm) for arm in out}
    for part,(pool,n) in enumerate(zip(POOLS,COUNTS)):
        for i in range(n):
            adj=ADJ[i//len(pool)];noun=pool[i%len(pool)];other=pool[(i+5)%len(pool)]
            l=(f"The {adj} {noun} is warm.",f"The {adj} {noun} is cold.")
            r=(f"The {adj} {other} is moving.",f"The {adj} {other} is still.")
            texts=(*l,*r,*(x+" "+y for x in l for y in r))
            obs=[read(t) for t in texts];g=_sha(["factorial-clause",part,i])
            for arm in out:
                v=[x[1][arm] for x in obs]
                out[arm][part].append(Quartet(sig[arm],g,tuple(x[0] for x in obs),tuple(v[:2]),tuple(v[2:4]),tuple(v[4:])))
    return sig,out,{"source_count":len(seen),"token_count":tokens_total,"receipt":receipt.hexdigest()}

def physical_probe(core,op,group,torch):
    # Diagnostic even when the candidate is unqualified. Never activate an
    # actual memory writer; repeat fixed unit-norm sensory drive eight times
    # per arm in independent strict rollback transactions.
    direct=np.asarray(group.outcomes[0])
    predicted=op.model.predict(group.left[0],group.right[0])[0][0]
    swapped=op.model.predict(group.right[0],group.left[0])[0][0]
    arms=[];signals=[]
    stamp=_receipt(core.dendritic_plateau_readout)
    before=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    for name,value in (("direct_observed",direct),("raw_prediction",predicted),("raw_swapped",swapped),("zero",np.zeros(64))):
        x=torch.as_tensor(value,dtype=torch.float32)
        raw_norm=float(x.norm())
        if raw_norm>1e-12:x=x/raw_norm
        spikes=[];drive=[];clocks=[]
        with core.evaluation_context(strict_content=True):
            for _ in range(8):
                out=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
                spikes.append(out.zone_spikes.detach().float().cpu().numpy().copy())
                drive.append(out.combined_l5_drive.detach().float().cpu().numpy().copy())
                clocks.append((int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick)))
            if clocks!=[(before[0]+i,before[1]+i) for i in range(1,9)]:raise RuntimeError("physical clock mismatch")
        if (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))!=before or _receipt(core.dendritic_plateau_readout)!=stamp:
            raise RuntimeError("physical rollback mismatch")
        signals.append((np.stack(spikes),np.stack(drive)))
        sp=[int(np.count_nonzero(v)) for v in spikes]
        arms.append({"arm":name,"raw_input_norm":raw_norm,"applied_norm":float(x.norm()),"clocks":clocks,
                     "nonzero_spikes_by_tick":sp,"l5_norm_by_tick":[float(np.linalg.norm(d)) for d in drive],
                     "first_spike_tick":next((i+1 for i,n in enumerate(sp) if n),None)})
    return {"scope":"actual repeated sensory drive; raw candidate diagnostic only, not qualified semantic or native readout",
            "operator_qualified":op.qualified,"arms":arms,"rollback":True,
            "prediction_spike_max_delta":float(np.max(np.abs(signals[0][0]-signals[1][0]))),
            "prediction_l5_max_delta":float(np.max(np.abs(signals[0][1]-signals[1][1]))),
            "swap_spike_max_delta":float(np.max(np.abs(signals[0][0]-signals[2][0]))),
            "swap_l5_max_delta":float(np.max(np.abs(signals[0][1]-signals[2][1])))}

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[8311,8317]);a=p.parse_args()
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    for name,digest in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/name).read_bytes()).hexdigest()!=digest:raise RuntimeError("BPE SHA mismatch")
    torch.set_num_threads(1)
    output={"scope":"actual disposable Flat source vectors and bounded repeated sensory drive; authored matched text interventions, no semantic chart or native readout authority","seeds":{}}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            before=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            sig,parts,receipt=acquire(core)
            after=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
            if before!=after:raise RuntimeError("input-only advanced physical clocks")
            arms={};physical={"status":"not scheduled; 32 bounded ticks on first seed"}
            for arm,groups in parts.items():
                op,r,base=learn(sig[arm],*groups[:3])
                held=held_report(op,base,groups[3])
                arms[arm]={"fit":r,"held":held}
                print(seed,arm,"mode",r["mode"],"rank",r["rank"],"qualified",r["qualified"],"held",held["actual"],
                      "raw",held["raw"],"additive",held["additive"],flush=True)
                if seed==a.seeds[0] and arm=="stock64":
                    physical=physical_probe(core,op,groups[3][0],torch)
                    print(seed,"composition physical",physical,flush=True)
        finally:core.close()
        output["seeds"][str(seed)]={"arms":arms,"input_receipt":receipt,"clocks_before":before,"clocks_after":after,"physical":physical}
        a.out.write_text(json.dumps(output,indent=2,allow_nan=False))
if __name__=="__main__":main()
