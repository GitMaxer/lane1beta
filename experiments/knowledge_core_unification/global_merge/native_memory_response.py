"""Experimental fixed HKB evidence->64D interaction on disposable native ticks.

Physical readout only; no native learning, no decoder training, no production
activation. Typed relation retrieval uses externally supplied address; not a
claim of autonomous semantic understanding. Matched orthogonal sham tests
whether any effect is simply generic input sensitivity.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import HOME,world,report
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from ziwago.organism.trainer_handoff import data_sha256

CUES=("Describe the current reading.","What is the status now?","Report the observed condition.",
      "Could you identify its state?","Tell me what the measurement shows.","What changed in the result?")
def unit(x):
    return x/max(np.linalg.norm(x),1e-12)

def code(field):
    # Fixed geometric basis and facet-specific orthogonal sign binding;
    # all coefficients come from recovered simplex/ordinal evidence.
    a=np.random.default_rng(20261230).choice((-1.,1.),size=(4,64))/8
    out=np.zeros(64)
    for i,lev,p in field.rows:
        z=np.asarray((*p,lev/63.))@a
        signs=np.random.default_rng(20100+i).choice((-1.,1.),size=64)
        out+=signs*np.roll(z,i)
    return unit(out)

def interact(x,z,g=.35):
    u=unit(x);v=z-float(z@u)*u
    if np.linalg.norm(v)<=1e-12:raise RuntimeError("collinear memory code")
    return (np.sqrt(1-g*g)*u+g*unit(v))*np.linalg.norm(x)

def native(core,seed,torch):
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False
    core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    w=world(seed+20000,12);who="held-0";key=(*HOME,"sense","agent",who,"patient")
    b=w.body
    f0=factual(b,_probe(key)).paired
    w1=w.states["held-1"]
    before=Memory.acquire(b,("sense",),width=256)
    known0=before.recover(key);assert known0[0]=="recovered"
    np.testing.assert_allclose(values(known0[1]),values(f0),rtol=0,atol=1e-8)
    for group in ("red","blue"):b.write(report("obs-"+who,group,who,w1,1),expected_prior=0)
    f1=factual(b,_probe(key)).paired
    after=before.refresh();known1=after.recover(key);assert known1[0]=="recovered" and before.recover(key)[0]=="stale"
    np.testing.assert_allclose(values(known1[1]),values(f1),rtol=0,atol=1e-8)
    for f,subject in ((f0,0),(f1,1)):
        m512=Memory.acquire(KnowledgeBody.loads(b.dumps()),("sense",),width=512) if subject else None
        if subject:np.testing.assert_allclose(values(m512.recover(key)[1]),values(f),rtol=0,atol=1e-8)
    z=[code(known0[1]),code(known1[1])]
    if np.linalg.norm(z[0]-z[1])<.1:raise RuntimeError("degenerate fixture")
    # Independent matched sham, same norm and x-angle after mixing.
    rng=np.random.default_rng(seed+73411);perm=rng.permutation(64);signs=rng.choice((-1.,1.),64)
    zz=[v[perm]*signs for v in z]
    queries=[core.compute_stimulus_vec64(core.encode_text(t)).detach().float().cpu().contiguous().numpy().reshape(64) for t in CUES]
    base=core.export_runtime_state();pin=digest()
    rtorch=torch.random.get_rng_state();rnp=np.random.get_state();rr=random.getstate()
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
        torch.random.set_rng_state(rtorch);np.random.set_state(rnp);random.setstate(rr)
        if digest()!=pin:raise RuntimeError("runtime exact restoration failed")
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    def run(x):
        restore()
        result=[]
        a=torch.as_tensor(x,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        for t in range(8):
            out=core._single_tick_cortical_step(a,hippocampal_learning_override=False)
            result.append(out.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
        end=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
        if end!=(start[0]+8,start[1]+8):raise RuntimeError("physical tick mismatch")
        return np.stack(result)
    rows={};ticktotal=0
    for mode in ("stock","bound","sham"):
        arm=[];raw=[]
        for i,x in enumerate(queries):
            pair=[]
            for j in (0,1):
                inp=x if mode=="stock" else interact(x,(z if mode=="bound" else zz)[j])
                if abs(np.linalg.norm(inp)-np.linalg.norm(x))>1e-5:raise RuntimeError("energy mismatch")
                if mode!="stock" and abs(float(unit(inp)@unit(x))-np.sqrt(1-.35**2))>1e-5:raise RuntimeError("angle mismatch")
                y=run(inp);ticktotal+=8;pair.append(y);raw.append(inp)
            if mode=="stock" and not np.array_equal(*pair):raise RuntimeError("same cue control diverged")
            arm.append(pair)
        a=np.array(arm)
        x=a.sum(2) # [cue,state,neuron]
        # Independent diagnostic centroid, no changes to native readout weights.
        centres=x[:3].mean(0)
        def pred(q):
            d=np.sum((centres-q)**2,axis=1)
            return None if abs(d[0]-d[1])<=1e-12 else int(np.argmin(d))
        preds=[[pred(q) for q in row] for row in x[3:]]
        rows[mode]=dict(spike_total=int(a.sum()),eventful_ticks=int(np.count_nonzero(a.sum(-1))),
            distinct_state_pairs=int(sum(not np.array_equal(p[0],p[1]) for p in a)),
            changed_neuron_ticks=int(np.count_nonzero(a[:,0]!=a[:,1])),
            held_correct=sum(v==j for row in preds for j,v in enumerate(row)),held_refused=sum(v is None for row in preds for v in row),
            held_wrong=sum(v is not None and v!=j for row in preds for j,v in enumerate(row)),
            output_sha=sha256(a.astype("<f4").tobytes()).hexdigest())
    restore()
    return dict(memory_before=before.generation,memory_after=after.generation,field_angle=float(z[0]@z[1]),
                matched_initial=pin,rollback_exact=True,physical_ticks=ticktotal,clock_after_restore=start,
                rows=rows,no_training=True)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out={}
    for f,h in ASSETS.items():
        if sha256((a.assets/"data/gpt2"/f).read_bytes()).hexdigest()!=h:raise RuntimeError("BPE mismatch")
    for seed in (9951,9967,9973):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation="coincidence",collect_telemetry=False)
        try:
            r=native(core,seed,torch)
            out[str(seed)]=r;print(seed,r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope="detached_HKB_memory_actual_native_physical_readout_only",assets=ASSETS,seeds=out),indent=2,sort_keys=True)+"\n")
if __name__=="__main__":main()
