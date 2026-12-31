"""Actual frozen Flat native gamma-role physical delivery experiment."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..purple_vsa2_compositional_source_p113.native import capture
from ..global_merge.native_memory_response import unit
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256

SEEDS=(10341,10343)
PAIRS=(("Mara","Ellis"),("Niko","Jules"))
FORMS=(("helped",0),("certainly helped",0),("was helped by",1),("was certainly helped by",1))
ARMS=("stock","static_role","ordered","surface","timing_shuffle")
LAYERS=("router","gate","spikes","mesh","l5")

def trial(core,seed,torch):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    # Flat actually configures only one slot (81 bins). Use the existing
    # multi-slot class at the organism_core composer configuration, detached;
    # never change the live Flat codec.
    from ziwago.cortex.genesis_engine import ThetaGammaSpikingPhaseMultiplexer
    assert core.temporal_codec.n_gamma_slots==1
    codec=ThetaGammaSpikingPhaseMultiplexer(d_vec=64,n_gamma_slots=6,bins_per_gamma=20)
    names=codec.ROLE_SLOT_NAMES
    rows={m:[] for m in ARMS};slot_receipts=[];source_pins=[]
    for pair in PAIRS:
        group={m:[] for m in ARMS}
        for mid,passive in FORMS:
            form={m:[] for m in ARMS}
            for direction in (0,1):
                agent=pair[direction];patient=pair[1-direction]
                a,b=(patient,agent) if passive else (agent,patient)
                text,v,sp,h=capture(core,a,b,mid,".")
                source_pins.append(h)
                identities=[unit(v[x:y].mean(0,dtype=float)) for x,y in sp]
                ids=tuple(core.encode_text(text));term=tuple(core.encode_text("helped"))
                hits=[i for i in range(len(ids)-len(term)+1) if ids[i:i+len(term)]==term]
                assert len(hits)==1
                t=hits[0];verb=unit(v[t:t+len(term)].mean(0,dtype=float))
                av,pv=identities[passive],identities[1-passive]
                data={names[0]:torch.as_tensor(av),names[1]:torch.as_tensor(verb),names[2]:torch.as_tensor(pv)}
                ras,_=codec.encode_roles_into_theta_spike_train(data)
                decoded,report=codec.decode_roles_from_theta_spike_train(ras,return_report=True)
                assert int(ras.count_nonzero())==192
                assert all(report["roles"][k]["available_neurons"]==64 for k in data)
                A,V,P=(unit(decoded[n].detach().float().cpu().numpy().astype(float)) for n in names[:3])
                slot_receipts.append(dict(source=h,raster=sha256(ras.numpy().tobytes()).hexdigest(),
                    agent_cos=float(A@av),patient_cos=float(P@pv),action_cos=float(V@verb)))
                stock=unit(stimulus(text));static=unit(np.roll(A,7)+np.roll(P,29)+np.roll(V,43))
                first,second=(P,A) if passive else (A,P)
                schedules={"stock":[stock]*8,"static_role":[static]*8,
                           "ordered":[V,A,V,P]*2,"surface":[V,first,V,second]*2,
                           "timing_shuffle":[A,A,V,V,P,P,V,V]}
                assert np.array_equal(np.sort(np.asarray(schedules["ordered"]),axis=0),np.sort(np.asarray(schedules["surface"]),axis=0))
                assert np.array_equal(np.sort(np.asarray(schedules["ordered"]),axis=0),np.sort(np.asarray(schedules["timing_shuffle"]),axis=0))
                if not passive:assert np.array_equal(schedules["ordered"],schedules["surface"])
                for m,seq in schedules.items():
                    z=np.asarray(seq);assert z.shape==(8,64) and np.allclose(np.linalg.norm(z,axis=1),1.,atol=1e-6)
                    form[m].append(z)
            for m in ARMS:group[m].append(form[m])
        for m in ARMS:rows[m].append(group[m])
    assert len(set(source_pins))==16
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
        for x in seq:
            inp=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
            out=core._single_tick_cortical_step(inp,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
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
    result={};active_ordered=None
    for m in ARMS:
        outputs={k:[] for k in LAYERS}
        for pair in rows[m]:
            rrk={k:[] for k in LAYERS}
            for form in pair:
                tt={k:[] for k in LAYERS}
                for seq in form:
                    o=run(seq)
                    for k,v in o.items():tt[k].append(v)
                for k,v in tt.items():rrk[k].append(v)
            for k,v in rrk.items():outputs[k].append(v)
        arrays={k:np.asarray(v) for k,v in outputs.items()}
        if m=="ordered":active_ordered={k:v[:,:2].copy() for k,v in arrays.items()}
        if m=="surface":
            assert all(np.array_equal(v[:,:2],active_ordered[k]) for k,v in arrays.items())
        met={}
        for k,a in arrays.items():
            f=a.reshape(2,4,2,-1);summed=a.sum(3)
            met[k]=dict(trajectory=eval_rows(f),integrated=eval_rows(summed),
                        distinct_trajectory=sum(not np.array_equal(v[0],v[1]) for row in f for v in row),
                        distinct_integrated=sum(not np.array_equal(v[0],v[1]) for row in summed for v in row),
                        sha256=sha256(a.astype("<f4").tobytes()).hexdigest())
        result[m]=met
        print(seed,m,{k:v["trajectory"]["correct"] for k,v in met.items()},flush=True)
    restore()
    def score(m,k):return result[m][k]["trajectory"]["correct"]
    gate=score("ordered","mesh")>=6 and score("ordered","spikes")>=6 and all(score("ordered","mesh")>=score(m,"mesh")+2 for m in ("static_role","surface"))
    return dict(seed=seed,ticks=ticks,owner_pin=pin,rollback_exact=True,slot_receipts=slot_receipts,
                norm_per_tick=1.,equal_active_control=True,metrics=result,gate=bool(gate))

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
            a.out.write_text(json.dumps(dict(scope="P118_native_role_phase_delivery",runtime=runtime,assets=ASSETS,seeds=out),sort_keys=True,indent=2)+"\n")
        finally:core.close()
if __name__=="__main__":main()
