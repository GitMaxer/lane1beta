"""P112: actual frozen Flat sensory->HKB->causal physical readout probe."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from ..hkb.bound_world import HOME,world,report
from ..hkb.body import KnowledgeBody
from ..hkb.superposition import Memory,_probe,values
from ..hkb.joint import factual
from ..hkb.contract import INDEX
from ..global_merge.native_memory_response import code,unit,interact
from ..blue_distributed_tangent.gram_sham import compile_sham
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256

SEEDS=(10201,10211,10223)
STATES=((-1,-1),(-1,1),(1,-1),(1,1))
GAIN=.5
# Wording families: each pair of source adjectives is independent of test.
FIT=(
 ("The measured trend is {}. The warning level is {}.",("falling","rising"),("low","high")),
 ("Readings show a {} tendency and a {} alert.",("downward","upward"),("minor","major")),
 ("Recorded change: {}; caution rating: {}.",("decrease","increase"),("minimal","severe")),
 ("The trajectory is {} with {} risk.",("descending","ascending"),("slight","substantial")),
)
CAL=(
 ("Evidence shows a {} progression and {} concern.",("declining","growing"),("small","large")),
 ("The reading is {} and the danger is {}.",("dropping","climbing"),("limited","serious")),
)
HELD=(
 ("The measurement is moving {} with {} hazard.",("lower","higher"),("negligible","considerable")),
 ("The instrument indicates a {} signal and {} alarm.",("weakening","strengthening"),("muted","critical")),
 ("Progression: {}; threat assessment: {}.",("receding","advancing"),("mild","grave")),
 ("Observed values are {}. Precaution: {}.",("diminishing","expanding"),("modest","extreme")),
)
CAL_Q=("What is the recorded condition?","Describe the instrument reading.")
HELD_Q=("What does the latest measurement show?","State the current recorded condition.",
        "Read the signal status.","Which situation does the evidence indicate?")
AXES=(INDEX["trend"],INDEX["warning"])

def source_text(family,state):
    t,a,b=family
    return t.format(a[(state[0]+1)//2],b[(state[1]+1)//2])

def state_field(state):
    return {i:((1.,0.,0.) if v<0 else (0.,0.,1.)) for i,v in zip(AXES,state,strict=True)}

def feature(field):
    d={i:p for i,_,p in field.rows}
    if set(d)!=set(AXES):raise ValueError("two source-qualified facets required")
    return np.array([1.,*(d[i][2]-d[i][0] for i in AXES)])

def fit_map(x,y):
    # intercept is not penalized; no held source or response in fit
    return np.linalg.solve(x.T@x+np.diag([0.,.1,.1]),x.T@y)

def native(core,seed,torch):
    def stimulus(t):
        return core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    w=world(seed+20000,4,reserved=("measure",))
    body=w.body;key=(*HOME,"sense","agent","measure","patient")
    recovered=[];pins=[];m_pins=[]
    # Fit fields from verified M, not a bypassed numerical target annotation.
    for i,state in enumerate(STATES):
        receipts=[]
        for g in ("red","blue"):
            receipts.append(body.write(report("measure-proof",g,"measure",state_field(state),i),
                                       expected_prior=i-1 if i else None).receipt)
        m=Memory.acquire(body,("sense",),width=256)
        mm=Memory.acquire(body,("sense",),width=512)
        r=m.recover(key);rr=mm.recover(key);assert r[0]==rr[0]=="recovered"
        np.testing.assert_allclose(values(r[1]),values(rr[1]),atol=1e-8,rtol=0.)
        np.testing.assert_allclose(values(r[1]),values(factual(body,_probe(key)).paired),atol=1e-8,rtol=0.)
        recovered.append(r[1]);pins=receipts;m_pins.append(m.generation)
    xx=np.stack([feature(recovered[j]) for f in FIT for j in range(3)])
    yy=np.stack([unit(stimulus(source_text(f,STATES[j]))) for f in FIT for j in range(3)])
    W=fit_map(xx,yy);Wpin=sha256(W.astype("<f8").tobytes()).hexdigest()
    z=[unit(feature(r)@W) for r in recovered]
    raw=[code(r) for r in recovered]
    q=[stimulus(x) for x in CAL_Q+HELD_Q]
    teacher=[[unit(stimulus(source_text(f,state))) for state in STATES] for f in CAL+HELD]
    rr=compile_sham(np.array(q),seed+76133)
    if rr is None:raise RuntimeError("no Gram-isometric complement")
    R,rank,dim=rr
    zz=[R@x for x in z]
    a=np.stack([interact(x,v,GAIN) for x in q for v in z])
    b=np.stack([interact(x,v,GAIN) for x in q for v in zz])
    gram=float(np.max(abs(a@a.T-b@b.T)));fa,fb=a.astype("<f4").astype(float),b.astype("<f4").astype(float)
    gram32=float(np.max(abs(fa@fa.T-fb@fb.T)));scale=max(1.,float(np.max(abs(a@a.T))))
    assert gram<=1e-9*scale and gram32<=1e-6*scale
    base=core.export_runtime_state();pin=digest()
    rtorch=torch.random.get_rng_state();rnp=np.random.get_state();rrandom=random.getstate()
    clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rtorch);np.random.set_state(rnp);random.setstate(rrandom)
        assert digest()==pin
    def arr(t):return t.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    def run(vec):
        nonlocal ticks
        restore()
        result={k:[] for k in ("router","gate","spikes","mesh","l5")}
        x=torch.as_tensor(vec,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for _ in range(8):
            out=core._single_tick_cortical_step(x,hippocampal_learning_override=False)
            frame=out.zone_event_frames[-1]
            for k,v in (("router",frame.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(arr(v))
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8)
        ticks+=8
        return {k:np.stack(v) for k,v in result.items()}
    keys=("router","gate","spikes","mesh","l5")
    def collect(mode,indices):
        rows={k:[] for k in keys}
        for i in indices:
            pair={k:[] for k in keys}
            for j in range(4):
                v=q[i] if mode=="stock" else interact(q[i],(
                    teacher[i][j] if mode=="direct" else z[j] if mode=="learned" else zz[j] if mode=="sham" else raw[j]),GAIN)
                o=run(v)
                for k in keys:pair[k].append(o[k])
            if mode=="stock":
                assert all(all(np.array_equal(x,pair[k][0]) for x in pair[k]) for k in keys)
            for k in keys:rows[k].append(pair[k])
        return {k:np.asarray(v) for k,v in rows.items()}
    cal=collect("direct",range(2))
    direct=collect("direct",range(2,6))
    arms={"direct":direct}
    for mode in ("stock","learned","sham","random"):
        arms[mode]=collect(mode,range(2,6))
    metrics={}
    for mode,rows in arms.items():
        stats={}
        for k,r in rows.items():
            centres=cal[k].sum(2).mean(0);x=r.sum(2);pos=direct[k].sum(2)
            pred=[]
            for row in x:
                dr=((row[:,None,:]-centres[None,:,:])**2).sum(-1)
                pred.append([None if np.sort(v)[1]-np.sort(v)[0]<=1e-12 else int(np.argmin(v)) for v in dr])
            corr=[]
            for i in range(len(x)):
                for aidx in range(4):
                    for bidx in range(aidx+1,4):
                        u=x[i,aidx]-x[i,bidx];v=pos[i,aidx]-pos[i,bidx]
                        if np.linalg.norm(u)>1e-12 and np.linalg.norm(v)>1e-12:corr.append(float(unit(u)@unit(v)))
            stats[k]=dict(correct=int(sum(v==j for row in pred for j,v in enumerate(row))),
                           wrong=int(sum(v is not None and v!=j for row in pred for j,v in enumerate(row))),
                           refused=int(sum(v is None for row in pred for v in row)),
                           novel_correct=int(sum(row[3]==3 for row in pred)),
                           signed_pair_cos_median=float(np.median(corr)) if corr else None,
                           signed_pair_count=len(corr),
                           sha256=sha256(r.astype("<f4").tobytes()).hexdigest())
        metrics[mode]=stats
    body.revoke(pins[0]);revoked=m.refresh();assert revoked.recover(key)[0]=="missing"
    refused=run(q[2]);assert all(np.array_equal(refused[k],arms["stock"][k][0,0]) for k in keys)
    restore();assert sha256(W.astype("<f8").tobytes()).hexdigest()==Wpin
    mesh={a:r["mesh"] for a,r in metrics.items()}
    gate=(mesh["direct"]["correct"]>=12 and mesh["learned"]["correct"]>=mesh["sham"]["correct"]+2
          and mesh["learned"]["wrong"]<=mesh["sham"]["wrong"]
          and mesh["learned"]["signed_pair_cos_median"] is not None
          and (mesh["sham"]["signed_pair_cos_median"] is not None and
               mesh["learned"]["signed_pair_cos_median"]>mesh["sham"]["signed_pair_cos_median"])
          and mesh["learned"]["novel_correct"]>=mesh["sham"]["novel_correct"])
    return dict(seed=seed,physical_ticks=ticks,owner_pin=pin,rollback_exact=True,width_parity=True,
        revoked_exact_stock=True,theta_pin=Wpin,memory_pins=m_pins,gram_delta=gram,native_gram_delta=gram32,
        sham_rank=rank,sham_complement=dim,gate=bool(gate),metrics=metrics,
        sensory_fit_families=len(FIT),held_families=len(HELD),held_unseen_combination=STATES[3])


def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True);p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3])
    assert runtime==("87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71",233)
    torch.set_num_threads(1);out={}
    for seed in a.seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=native(core,seed,torch);out[str(seed)]=r
            print(seed,"ticks",r["physical_ticks"],"gate",r["gate"],{k:v["mesh"] for k,v in r["metrics"].items()},flush=True)
            a.out.write_text(json.dumps(dict(scope="P112_actual_frozen_native_source_concordance",runtime=runtime,
                assets=ASSETS,torch=torch.__version__,gain=GAIN,seeds=out),indent=2,sort_keys=True)+"\n")
        finally:core.close()
if __name__=="__main__":main()
