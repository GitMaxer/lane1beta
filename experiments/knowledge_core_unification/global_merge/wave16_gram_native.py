"""Wave16 fresh CPU witness: whole stimulus Gram-isometric native sham."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,world,report
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody,_receipt
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256
from .native_memory_response import code,unit,interact
from ..blue_distributed_tangent.gram_sham import compile_sham

from .native_panel import CUES,WAVE16_SEEDS,WAVE16_CUES,panel_identity

def native(core,seed,torch,*,cues=CUES,replicate=False):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    w=world(seed+20000,12);who="held-0";key=(*HOME,"sense","agent",who,"patient")
    b=w.body;frozen=KnowledgeBody.loads(b.dumps());fa=factual(frozen,_probe(key)).paired
    m0=Memory.acquire(frozen,("sense",),width=256)
    m05=Memory.acquire(frozen,("sense",),width=512)
    q0=m0.recover(key);q05=m05.recover(key);assert q0[0]==q05[0]=="recovered"
    np.testing.assert_allclose(values(q0[1]),values(q05[1]),atol=1e-8,rtol=0)
    np.testing.assert_allclose(values(q0[1]),values(fa),atol=1e-8,rtol=0)
    pins=[]
    for group in ("red","blue"):
        pins.append(b.write(report("obs-"+who,group,who,w.states["held-1"],1),expected_prior=0).receipt)
    m1=Memory.acquire(b,("sense",),width=256);m15=Memory.acquire(b,("sense",),width=512)
    q1=m1.recover(key);q15=m15.recover(key);assert q1[0]==q15[0]=="recovered"
    np.testing.assert_allclose(values(q1[1]),values(q15[1]),atol=1e-8,rtol=0)
    np.testing.assert_allclose(values(q1[1]),values(factual(b,_probe(key)).paired),atol=1e-8,rtol=0)
    z=[code(q0[1]),code(q1[1])];assert np.linalg.norm(z[0]-z[1])>.1
    cue_ids=[tuple(core.encode_text(t)) for t in cues]
    if len(set(cue_ids))!=len(cues) or not all(cue_ids):raise ValueError("cue BPE collision or empty input")
    if replicate and set(cue_ids)&{tuple(core.encode_text(t)) for t in WAVE16_CUES+CUES}:
        raise ValueError("replication cue BPE overlaps historical panel")
    queries=[core.compute_stimulus_vec64(list(ids)).detach().float().cpu().contiguous().numpy().reshape(64).astype(np.float64) for ids in cue_ids]
    sham=compile_sham(np.array(queries),seed+73411)
    if sham is None:raise RuntimeError("cue subspace leaves no qualified sham")
    rotation,rank,dim=sham
    zz=[rotation@v for v in z]
    a=np.stack([interact(x,q,.75) for x in queries for q in z])
    bpanel=np.stack([interact(x,q,.75) for x in queries for q in zz])
    gram_delta=float(np.max(abs(a@a.T-bpanel@bpanel.T)))
    fpa,fpb=a.astype("<f4").astype(float),bpanel.astype("<f4").astype(float)
    native_gram_delta=float(np.max(abs(fpa@fpa.T-fpb@fpb.T)))
    scale=max(1.,float(np.max(abs(a@a.T))))
    assert gram_delta<=1e-9*scale and native_gram_delta<=1e-6*scale,(gram_delta,native_gram_delta,scale)
    base=core.export_runtime_state();pin=digest()
    rtorch=torch.random.get_rng_state();rnp=np.random.get_state();rr=random.getstate()
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rtorch);np.random.set_state(rnp);random.setstate(rr)
        if digest()!=pin:raise RuntimeError("runtime exact restoration failed")
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def arr(t):return t.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
    def run(x):
        restore();result={k:[] for k in ("router","gate","spikes","mesh","l5")}
        a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for t in range(8):
            out=core._single_tick_cortical_step(a,hippocampal_learning_override=False)
            frame=out.zone_event_frames[-1]
            for k,v in (("router",frame.router_input),("gate",out.gating_weights),("spikes",out.zone_spikes),
                        ("mesh",out.mesh_activity),("l5",out.combined_l5_drive)):
                result[k].append(arr(v))
        end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        if end!=(start[0]+8,start[1]+8):raise RuntimeError("tick mismatch")
        return {k:np.stack(v) for k,v in result.items()}
    rows={};ticktotal=0;stock=None
    arms=(("stock",0.),("bound75",.75),("sham75",.75))
    for mode,g in arms:
        arm={k:[] for k in ("router","gate","spikes","mesh","l5")}
        for i,x in enumerate(queries):
            pair=[]
            for j in (0,1):
                inp=x if g==0 else interact(x,(z if mode.startswith("bound") else zz)[j],g)
                assert abs(np.linalg.norm(inp)-np.linalg.norm(x))<1e-5
                if g:assert abs(float(unit(inp)@unit(x))-np.sqrt(1-g*g))<1e-5
                if g and mode.startswith("bound"):
                    m=(m0,m1)[j];assert m.current()
                pair.append(run(inp));ticktotal+=8
            for k in arm:
                if mode=="stock":assert np.array_equal(pair[0][k],pair[1][k])
                arm[k].append([pair[0][k],pair[1][k]])
        arm={k:np.array(v) for k,v in arm.items()}
        if mode=="stock":stock={k:v[0,0].copy() for k,v in arm.items()}
        metrics={}
        for k,a in arm.items():
            x=a.sum(2);centres=x[:2].mean(0)
            def pred(q):
                d=np.sum((centres-q)**2,axis=1)
                return None if abs(d[0]-d[1])<=1e-12 else int(np.argmin(d))
            preds=[[pred(q) for q in row] for row in x[2:]]
            distances=np.linalg.norm((a[:,0]-a[:,1]).reshape(len(cues),-1),axis=1)
            metrics[k]=dict(differing_pairs=int(np.count_nonzero(distances>1e-8)),
                l2_delta=distances.tolist(),max_abs_delta=float(np.max(abs(a[:,0]-a[:,1]))),
                held_predictions=preds,held_correct=sum(v==j for row in preds for j,v in enumerate(row)),
                held_refused=sum(v is None for row in preds for v in row),
                held_wrong=sum(v is not None and v!=j for row in preds for j,v in enumerate(row)),
                sha256=sha256(a.astype("<f4").tobytes()).hexdigest())
        rows[mode]=metrics
    # Current M revoked: old exact read is stale, new generation missing.
    b.revoke(pins[0]);assert m1.recover(key)[0]=="stale"
    revoked=m1.refresh();assert revoked.recover(key)[0]=="missing"
    # No proof -> readout must bypass; exact same physical result as stock.
    denied=run(queries[0]);ticktotal+=8
    assert all(np.array_equal(denied[k],stock[k]) for k in stock)
    restore()
    return dict(memory_before=m0.generation,memory_after=m1.generation,memory_revoked=revoked.generation,
                field_angle=float(z[0]@z[1]),sham_rank=rank,sham_complement=dim,gram_delta=gram_delta,native_gram_delta=native_gram_delta,matched_initial=pin,rollback_exact=True,physical_ticks=ticktotal,
                refusal_exact_stock=True,width_parity_256_512=True,clock_after_restore=start,rows=rows,cue_bpe_ids=cue_ids,no_training=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);p.add_argument("--replication",action="store_true",help="require explicit fresh owner seeds and cue templates")
    p.add_argument("--seeds",type=int,nargs="+",default=WAVE16_SEEDS)
    p.add_argument("--cues",nargs=4,default=WAVE16_CUES)
    a=p.parse_args();panel=panel_identity(a.seeds,a.cues,a.replication)
    torch.set_num_threads(1);out={}
    for f,h in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    seeds=tuple(a.seeds)
    cues=tuple(a.cues)
    for seed in seeds:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=native(core,seed,torch,cues=cues,replicate=a.replication);out[str(seed)]=r
            print(seed,{m:{k:(v["differing_pairs"],v["held_correct"],v["held_wrong"],v["held_refused"]) for k,v in rows.items()} for m,rows in r["rows"].items()},flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="wave16_native_memory_readout_full_gram_isometric_sham",assets=ASSETS,seeds=out,replication=a.replication,cues=cues,panel=panel),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
