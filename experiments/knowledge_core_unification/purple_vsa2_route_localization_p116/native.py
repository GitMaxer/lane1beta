"""Actual CPU positive-control localization (not semantic memory)."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_native_concordance_p112.native import STATES,FIT,CAL,HELD,source_text
from ..global_merge.native_memory_response import interact,unit
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

SEEDS=(10301,10309)
GAINS=(.25,.5,.75)
QS=("Which conditions were measured?","Describe the recorded situation.",
    "Review the observed status.","What did the instrument report?")
FAMILIES=(FIT[1],CAL[0],HELD[2],HELD[3])
LAYERS=("source","mixed","router","gate","spikes","mesh","l5")

def assess(cal,held):
    centres=cal.mean(0)
    hits=wrong=refused=0
    for row in held:
        dr=((row[:,None,:]-centres[None,:,:])**2).sum(-1)
        for j,r in enumerate(dr):
            if np.sort(r)[1]-np.sort(r)[0]<=1e-12:refused+=1
            elif np.argmin(r)==j:hits+=1
            else:wrong+=1
    return dict(correct=hits,wrong=wrong,refused=refused)

def trial(core,seed,torch):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    q=np.stack([stimulus(x) for x in QS])
    teach=np.array([[unit(stimulus(source_text(f,s))) for s in STATES] for f in FAMILIES])
    base=core.export_runtime_state();pin=digest()
    tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
    clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
        assert digest()==pin
    def run(vec):
        nonlocal ticks
        restore()
        result={k:[] for k in LAYERS[2:]}
        x=torch.as_tensor(vec,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for _ in range(8):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            for k,v in (("router",f.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(v.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8)
        ticks+=8
        # Exact trajectory and integrated response are both measured.
        return {k:np.stack(v) for k,v in result.items()}
    stock=[run(v) for v in q]
    summary={}
    for g in GAINS:
        group={}
        for panel in ("repeat","new_lexical"):
            raw={k:[] for k in LAYERS}
            for i,query in enumerate(q):
                rows={k:[] for k in LAYERS}
                for j in range(4):
                    z=teach[0 if panel=="repeat" else i,j]
                    x=interact(query,z,g)
                    result=run(x)
                    rows["source"].append(z);rows["mixed"].append(x.astype("<f4"))
                    for k,v in result.items():rows[k].append(v)
                for k,v in rows.items():raw[k].append(v)
            met={}
            for k,v in raw.items():
                a=np.asarray(v)
                x=a if k in ("source","mixed") else a.sum(2)
                center=x-x.mean(1,keepdims=True)
                m=dict(absolute=assess(x[:2],x[2:]),group_centered=assess(center[:2],center[2:]),
                       distinct_integrated=[int(len(np.unique(row,axis=0))) for row in x],
                       distinct_trajectory=[int(len(np.unique(row.reshape(4,-1),axis=0))) for row in a],
                       receipt=sha256(a.astype("<f4").tobytes()).hexdigest())
                if k!="source":
                    b=q.astype("<f4") if k=="mixed" else np.stack([r[k].sum(0) for r in stock])
                    z=x-b[:,None,:]
                    m["matched_stock_delta"]=assess(z[:2],z[2:])
                met[k]=m
            group[panel]=met
        summary[str(g)]=group
        print(seed,g,{p:{k:v["absolute"]["correct"] for k,v in m.items()} for p,m in group.items()},flush=True)
    restore()
    return dict(seed=seed,ticks=ticks,owner_pin=pin,rollback_exact=True,metrics=summary)

def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in SEEDS:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=trial(core,seed,torch);out[str(seed)]=r
            a.out.write_text(json.dumps(dict(scope="P116_actual_direct_source_first_loss",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
