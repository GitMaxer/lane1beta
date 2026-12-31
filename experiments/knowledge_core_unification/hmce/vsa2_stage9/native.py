"""Stage9 causal native phase-switch test with event-latched recurrence."""
import argparse,copy,json,random
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage6.physical import reference_memory
from ..vsa2_stage7.physical import readonly,clock
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from ziwago.cortex.moe_cortex import CorticalSynapticMesh
from ..vsa2_stage8.event_credit import Policy as InstantPolicy,scope
from ..vsa2_stage8.physical import counts,serial
from .trace import Policy,transport

@contextmanager
def shadow(core):
    owner=core.moe_cortex.synaptic_mesh;original=CorticalSynapticMesh.integrate;base=owner.base_retention;rows=[]
    def step(m,*args,**kwargs):
        if m is not owner or m.base_retention==base:return original(m,*args,**kwargs)
        clone=copy.deepcopy(m);clone.base_retention=base
        a=original(clone,*args,**kwargs);b=original(m,*args,**kwargs)
        rows.append(dict(tick=b.tick_id,actual_retention=b.recurrent_retention,stock_retention=a.recurrent_retention,
            newly_zonal=int(((b.final_source>=0)&(a.final_source<0)).sum()),lost_zonal=int(((a.final_source>=0)&(b.final_source<0)).sum()),
            changed_sources=int((a.final_source!=b.final_source).sum()),activity_l2=float((a.activity-b.activity).norm()),
            counterfactual_stock_final=a.final_source,actual_final=b.final_source))
        return b
    try:CorticalSynapticMesh.integrate=step;yield rows
    finally:CorticalSynapticMesh.integrate=original

def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        readonly(c);rec,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in rec]);texts=('What is the reported charge?','Tell me about this charge.','Which charge does the note describe?');q=np.stack([c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy() for t in texts]);R,_,_=compile_sham(q,seed+8783)
        seqs=((0,1),(1,2),(2,0));pairs=[tuple(interact(q[i],zs[j],.65) for j in source) for i,source in enumerate(seqs)];shams=[tuple(interact(q[i],R@zs[j],.65) for j in source) for i,source in enumerate(seqs)]
        x=np.stack(pairs).reshape(6,64).astype('f4').astype(float);y=np.stack(shams).reshape(6,64).astype('f4').astype(float);gram=float(np.max(abs(x@x.T-y@y.T)));assert gram<1e-6
        base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}));p=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();start=clock(c)
        def reset():
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==p and clock(c)==start
        def trial(i,arm,mode,policy,source=pairs):
            reset()
            from contextlib import nullcontext
            with shadow(c) as cf:
                with (transport(c,mode,policy) if mode in ('latched','fixed') else nullcontext([])) as receipts:
                    with scope(c,'adaptive' if mode=='instant' else 'stock',InstantPolicy()) as es:
                        for j in range(12):
                            t=torch.as_tensor(source[i][0 if j<4 else 1],dtype=c.moe_cortex.w_router.dtype)
                            c._single_tick_cortical_step(t,hippocampal_learning_override=False)
            if receipts:
                assert len(receipts)==len(es)
                for x,y in zip(receipts,es,strict=True):
                    assert x['tick']==y['tick'] and x['actual_retention']==y['retention']
                    if x['gain']<1:
                        assert x['source_tick']<x['tick'] and not x['has_input'] and x['awake']
            assert len(es)==12 and clock(c)==(start[0]+12,start[1]+12)
            r=dict(index=i,whole=counts(es),after_switch=counts(es[4:]),counterfactual=dict(ticks=len(cf),newly_zonal=sum(x['newly_zonal'] for x in cf),lost_zonal=sum(x['lost_zonal'] for x in cf),changed_sources=sum(x['changed_sources'] for x in cf),activity_l2=sum(x['activity_l2'] for x in cf)),
                eligible_factors=[r['gain'] for r in receipts if r['eligible']], transport_ticks=sum(r['gain']<1 for r in receipts), recurrent_only_changes=sum(r['gain']<1 and not r['has_input'] for r in receipts))
            fp.write(json.dumps(dict(seed=seed,track='latched_source_switch',arm=arm,summary=r,events=es,counterfactual=cf,transport_receipts=receipts),default=serial,allow_nan=False)+'\n');fp.flush();return r
        policy=Policy();fit=trial(0,'latched_fit','latched',policy);f=fit['eligible_factors'];policy=replace(policy,fixed=float(np.mean(f)) if f else 1.);arms={}
        for arm,mode in (('stock','stock'),('instant','instant'),('latched','latched'),('fixed','fixed'),('gram_sham','latched')):
            arms[arm]=[trial(i,arm,mode,policy,source=shams if arm=='gram_sham' else pairs) for i in (1,2)];print(seed,'stage9 switch',arm,[(r['after_switch']['event_ticks'],r['counterfactual']) for r in arms[arm]],flush=True)
        reset();return dict(seed=seed,runtime=runtime_package_sha256(ROOT),physical_ticks=132,fit=fit,policy=policy.__dict__,gram_error=gram,arms=arms,rollback_exact=True)
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));f.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
