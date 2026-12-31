"""Actual native early source-role pulse with matched serial shams."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_phase_preserve_p122.panel import prepare
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

SEEDS=(10431,10433)
PAIRS=(("Tara","Edgar"),("Nora","Felix"))
FORMS=(("helped",0),("certainly helped",0),("was helped by",1),("was certainly helped by",1))
ARMS=("stock","direct_role","simultaneous75","role2","sham2","role4","sham4")
LAYERS=("router","gate","spikes","mesh","l5")

def trial(core,seed,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    p=prepare(core,seed,torch,PAIRS,FORMS)
    cues=p.pop("cues");direct=p.pop("direct");mixed=p.pop("mixed");sham_role=p.pop("sham_role")
    def expand(v,n):return np.repeat(v[:,None,:],n,axis=1)
    arrays={"stock":expand(cues,8),"direct_role":expand(direct,8),"simultaneous75":expand(mixed,8)}
    grams={}
    for n in (2,4):
        C=expand(cues,8-n);R=expand(direct,n);S=expand(sham_role,n)
        arrays["role"+str(n)]=np.concatenate((R,C),axis=1)
        arrays["sham"+str(n)]=np.concatenate((S,C),axis=1)
        assert np.array_equal(arrays["role"+str(n)][:,n:],arrays["stock"][:,n:])
        assert np.array_equal(arrays["sham"+str(n)][:,n:],arrays["stock"][:,n:])
        a,b=(arrays[m+str(n)].reshape(-1,64) for m in ("role","sham"))
        gram=float(np.max(abs(a@a.T-b@b.T)));fa,fb=a.astype("<f4").astype(float),b.astype("<f4").astype(float)
        gram32=float(np.max(abs(fa@fa.T-fb@fb.T)));assert gram<=1e-9 and gram32<=1e-6
        grams[str(n)]=dict(gram=gram,native_gram=gram32)
    for v in arrays.values():np.testing.assert_allclose(np.linalg.norm(v,axis=-1),np.broadcast_to(np.linalg.norm(cues,axis=1)[:,None],(16,8)),atol=1e-7,rtol=0.)
    base=core.export_runtime_state();pin=digest()
    tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate()
    clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr)
        assert digest()==pin
    def run(seq):
        nonlocal ticks
        restore();result={k:[] for k in LAYERS}
        for v in seq:
            x=torch.as_tensor(v,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
            for k,v in (("router",f.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(v.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8)
        ticks+=8
        return {k:np.stack(v) for k,v in result.items()}
    def eval_rows(x):
        correct=wrong=refused=0
        for pair in x:
            centres=pair[:2].mean(0)
            for form in pair[2:]:
                for j,v in enumerate(form):
                    dr=((centres-v)**2).sum(-1)
                    if abs(dr[0]-dr[1])<=1e-12:refused+=1
                    elif int(np.argmin(dr))==j:correct+=1
                    else:wrong+=1
        return dict(correct=correct,wrong=wrong,refused=refused)
    result={}
    for mode in ARMS:
        outputs={k:[] for k in LAYERS}
        for seq in arrays[mode]:
            o=run(seq)
            for k,a in o.items():outputs[k].append(a)
        met={}
        for k,r in outputs.items():
            a=np.asarray(r);x=a.reshape(2,4,2,-1);summed=a.sum(1).reshape(2,4,2,-1)
            prefix=a[:,:4].reshape(2,4,2,-1);suffix=a[:,4:].reshape(2,4,2,-1)
            met[k]=dict(trajectory=eval_rows(x),integrated=eval_rows(summed),
                        prefix4=eval_rows(prefix),suffix4=eval_rows(suffix),prefix2=eval_rows(a[:,:2].reshape(2,4,2,-1)),suffix2=eval_rows(a[:,2:].reshape(2,4,2,-1)),
                        distinct_trajectory=sum(not np.array_equal(v[0],v[1]) for row in x for v in row),
                        sha256=sha256(a.astype("<f4").tobytes()).hexdigest())
        result[mode]=met
        print(seed,mode,{k:v["trajectory"]["correct"] for k,v in met.items()},flush=True)
    restore()
    def score(m,k):return result[m][k]["trajectory"]
    d,b,s=score("direct_role","mesh"),score("role2","mesh"),score("sham2","mesh")
    bs,ss=score("role2","spikes"),score("sham2","spikes")
    gate=(d["correct"]>=6 and b["correct"]>=6 and bs["correct"]>=6 and b["correct"]>=s["correct"]+2
          and bs["correct"]>=ss["correct"]+2 and b["wrong"]<=s["wrong"] and bs["wrong"]<=ss["wrong"])
    return dict(seed=seed,ticks=ticks,owner_pin=pin,**p,grams=grams,
                rollback_exact=True,remaining_cue_inputs_exact_stock=True,metrics=result,gate=bool(gate))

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
            a.out.write_text(json.dumps(dict(scope="P126_native_early_role_pulse",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
