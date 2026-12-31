"""Two-seed native path interventions and retained recurrent learning."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage6.physical import reference_memory
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage8.physical import param,install,counts,serial,learn as ridge,score
from ..vsa2_stage8.event_credit import scope as capture
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from .paths import paths,learn

def run(seed,fp,*,speech=True):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        readonly(c);rec,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in rec])
        texts=('Report the meaning of this charge.','Which charge is mentioned here?','Can you clarify this charge?')
        q=np.stack([c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy() for t in texts])
        R,_,_=compile_sham(q,seed+10087)
        panel=np.stack([[interact(x,z,.65) for z in zs] for x in q]);sham=np.stack([[interact(x,R@z,.65) for z in zs] for x in q])
        a=panel.reshape(-1,64);b=sham.reshape(-1,64);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<1e-6
        base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}));pin=digest()
        rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();start=clock(c)
        m=c.moe_cortex.synaptic_mesh;w0=m.recurrent_connection_weights.clone();d0=param(c)
        def reset(w=w0,d=d0):
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            assert digest()==pin and clock(c)==start
            c.moe_cortex.synaptic_mesh.recurrent_connection_weights.copy_(w);install(c,d)
        ticks=0;features={};arms={}
        def trial(i,j,arm,mode,w=w0,d=d0,learn_mode=None,source=panel):
            nonlocal ticks
            reset(w,d)
            with paths(c,mode,authorize_commit=learn_mode in ('local','sham')) as ps:
                with capture(c,'stock',authorize_commit=learn_mode=='local') as es:
                    for k in range(9):
                        # Fit and held source switch: start from preceding class;
                        # target is never supplied to the path learning rule.
                        v=source[i,(j+2)%3 if k<3 else j]
                        c._single_tick_cortical_step(torch.as_tensor(v,dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
            assert len(ps)==len(es)==9 and clock(c)==(start[0]+9,start[1]+9)
            assert all(x['tick']==y['tick'] for x,y in zip(ps,es,strict=True))
            assert torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w)
            a=learn(c,ps,sham=learn_mode=='sham',dendrite_events=es if learn_mode=='local' else None) if learn_mode in ('local','sham') else dict(updates=0,delta=0.,receipts=0)
            du=a.pop('dendritic_credit',[])
            wnext=c.moe_cortex.synaptic_mesh.recurrent_connection_weights.clone();dnext=param(c)
            v=np.concatenate([x['activity'].cpu().numpy() for x in ps[3:]])
            r=dict(i=i,j=j,counts=counts(es),eligible_ticks=sum(x['eligible'] for x in ps),dose=sum(x['dose'] for x in ps),
                   cf_l2=sum(x['counterfactual_l2'] for x in ps),cf_sources=sum(x['counterfactual_sources'] for x in ps),
                   max_mass_error=max(x['mass_error'] for x in ps),contacts=sum(x['changed_contacts'] for x in ps),learning=a,dendritic_updates=sum(x['native_update']>0 for x in du))
            private=[{k:(vars(v) if k=='sample' and v is not None else v) for k,v in x.items()} for x in ps]
            fp.write(json.dumps(dict(seed=seed,track='path_native',arm=arm,summary=r,paths=private,events=es,dendritic_credit=du),default=serial,allow_nan=False)+'\n');fp.flush();ticks+=9
            return r,v,wnext,dnext
        fit=[trial(0,j,'stock_fit','stock') for j in range(3)]
        rd=ridge(np.stack([v for r,v,w,d in fit]),np.arange(3))
        trained={};training={}
        for mode in ('local','sham'):
            w=w0;d=d0;rows=[]
            for j in range(3):
                r,_,w,d=trial(0,j,'train_'+mode,'stock',w,d,learn_mode=mode);rows.append(r)
            trained[mode]=(w,d);training[mode]=dict(rows=rows,recurrent_delta=float((w-w0).norm()),dendrite_retained=mode=='local')
            # Independent unrelated input, then dynamic rollback and exact transplant.
            reset(w,d);x=c.compute_stimulus_vec64(c.encode_text('An unrelated bird sits above a garden.'))
            with paths(c,'stock') as ps:
                with capture(c,'stock') as es:
                    for _ in range(3):c._single_tick_cortical_step(x,hippocampal_learning_override=False)
            ticks+=len(es);assert torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w)
            fp.write(json.dumps(dict(seed=seed,track='distractor',arm=mode,events=es),default=serial,allow_nan=False)+'\n')
            reset(w,d);assert torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w);training[mode]['retention_exact']=True
        for arm,mode,w,d,src in (
          ('stock','stock',w0,d0,panel),('path','local',w0,d0,panel),('slot_sham','sham',w0,d0,panel),
          ('gram_sham','local',w0,d0,sham),('learned_recurrent','stock',trained['local'][0],d0,panel),('learned_sham','stock',trained['sham'][0],d0,panel)):
            rows=[trial(i,j,arm,mode,w,d,source=src) for i in (1,2) for j in range(3)]
            arms[arm]=dict(rows=[r for r,v,w,d in rows],diagnostic=score(rd,np.stack([v for r,v,w,d in rows]),np.tile(np.arange(3),2)))
            print(seed,arm,arms[arm]['diagnostic']['correct'],sum(r['cf_l2'] for r,v,w,d in rows),flush=True)
        reset();result=dict(seed=seed,runtime=runtime_package_sha256(ROOT),physical_ticks=ticks,gram_error=gram,training=training,arms=arms,rollback_exact=True)
        if speech:
            from .speech import run as spoken
            result['speech']=spoken(c,reset,d0,trained['local'][1],seed,fp)
            reset()
        return result
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));p.add_argument('--no-speech',action='store_true');a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f,speech=not a.no_speech));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
