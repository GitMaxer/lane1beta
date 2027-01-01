"""Prespecified supplementary controls after fit-only no-overlap observation.
Same-cohort sensor ablation and longer native event-switch challenge.
"""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
from collections import Counter
import torch,numpy as np
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage7.physical import readonly,clock
from ..vsa2_stage8.physical import serial,counts,learn as ridge,score
from ..vsa2_stage8.event_credit import scope as capture
from ..vsa2_stage6.physical import reference_memory
from ..vsa2_stage9.local_readout import fit
from ..vsa2_stage10.factors import views
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from . import composition as co,readout as ro
from .credit import margin_scope,native_learn

def control(c,seed,fp):
    data=[]
    for g,p,t,fs in co.corpus():
        s,e,v=views(c,t);data.append((g,p,t,fs,s,e,v))
    owner,mem,_,_=co.acquire(data,seed);pin=owner.digest();single=[];fused=[]
    for i,p in enumerate(co.NAMES):
        def subset(q):return [(v,fs[i]) for g,part,t,fs,s,e,v in data if part in (q,q+'_unknown')]
        m=[fit(subset('fit'),subset('cal'),w,mode) for w in co.WINDOWS for mode in ('native','lexical','hybrid')]
        m.sort(key=lambda m:(-m.valid,co.WINDOWS.index(m.window),m.mode));single.append(m[0].read);fused.append(co.fit_views(subset('fit'),subset('cal'))[0])
    arms={}
    for name,models in (('same_cohort_single',single),('same_cohort_fused',fused)):
        stats=Counter()
        for g,part,t,fs,s,e,v in data:
            if not part.startswith('held'):continue
            r=[co.retrieve(mem,p,m(v)) for p,m in zip(co.NAMES,models)];ct=ro.score(r,fs);stats.update(ct)
            fp.write(json.dumps(dict(seed=seed,track='cohort_control',arm=name,group=g,counts=dict(ct)))+'\n')
        arms[name]=dict(stats)
    assert owner.digest()==pin
    return dict(observations=len(data),arms=arms,owner_unchanged=True)

def challenge(c,seed,fp):
    readonly(c);rec,_,_=reference_memory(seed);zs=np.stack([code(a) for a,b in rec])
    texts=('Report the meaning of this charge.','Which charge is mentioned here?')
    q=np.stack([c.compute_stimulus_vec64(c.encode_text(t)).detach().float().cpu().numpy() for t in texts]);R,_,_=compile_sham(q,seed+11007)
    real=np.stack([[interact(x,z,.65) for z in zs] for x in q]);sham=np.stack([[interact(x,R@z,.65) for z in zs] for x in q])
    aa=real.reshape(-1,64);bb=sham.reshape(-1,64);gram=float(np.max(abs(aa@aa.T-bb@bb.T)));assert gram<1e-6
    m=c.moe_cortex.synaptic_mesh;w0=m.recurrent_connection_weights.clone();base=c.export_runtime_state();digest=lambda:data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
    bp=digest();start=clock(c);rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate()
    def reset(w=w0):
        c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
        assert digest()==bp and clock(c)==start;c.moe_cortex.synaptic_mesh.recurrent_connection_weights.copy_(w)
    ticks=0
    def trial(i,j,arm,mode,w=w0,src=real,train=None):
        nonlocal ticks
        reset(w)
        with margin_scope(c,mode,authorize_commit=bool(train)) as ms:
            with capture(c,'stock') as es:
                for k in range(9):c._single_tick_cortical_step(torch.as_tensor(src[i,(j+2)%3 if k<3 else j],dtype=c.moe_cortex.w_router.dtype),hippocampal_learning_override=False)
        assert len(ms)==len(es)==9 and clock(c)==(start[0]+9,start[1]+9) and torch.equal(c.moe_cortex.synaptic_mesh.recurrent_connection_weights,w)
        learn=native_learn(c,ms,sham=train=='rotate') if train else dict(updates=0,delta=0.,receipts=0)
        new=c.moe_cortex.synaptic_mesh.recurrent_connection_weights.clone()
        r=dict(near_ticks=sum(x['eligible'] for x in ms),near_cells=sum(int(x['near'].sum()) for x in ms),dose=sum(x['dose'] for x in ms),winner_changes=sum(x['source_change'] for x in ms),cf_l2=sum(x['l2'] for x in ms),max_mass_error=max(x['mass_error'] for x in ms),learning=learn,contact_changes=sum(x['contacts'] for x in ms),counts=counts(es))
        raw=[{k:(vars(v) if k=='sample' and v is not None else v) for k,v in x.items()} for x in ms]
        fp.write(json.dumps(dict(seed=seed,track='margin_challenge',arm=arm,index=j,summary=r,events=es,mesh=raw),default=serial,allow_nan=False)+'\n');fp.flush();ticks+=9
        return r,np.concatenate([e['mesh'].cpu().numpy().ravel() for e in es[3:]]),new
    fitrows=[trial(0,j,'fit','stock') for j in range(3)];rd=ridge(np.stack([v for r,v,w in fitrows]),np.arange(3))
    training={};trained={}
    for tr in ('local','rotate'):
        w=w0;rs=[]
        for j in range(3):
            r,_,w=trial(0,j,'train_'+tr,'stock',w,train=tr);rs.append(r)
        trained[tr]=w
        training[tr]=dict(updates=sum(r['learning']['updates'] for r in rs),receipts=sum(r['learning']['receipts'] for r in rs),delta=float((w-w0).norm()),near_ticks=sum(r['near_ticks'] for r in rs))
    arms={}
    for arm,mode,w,src in (('stock','stock',w0,real),('margin','margin',w0,real),('slot_sham','slot_sham',w0,real),('gram_sham','margin',w0,sham),('local_learned','stock',trained['local'],real),('rotate_learned','stock',trained['rotate'],real)):
        rs=[trial(1,j,arm,mode,w,src) for j in range(3)]
        arms[arm]={k:sum(r[k] for r,v,w in rs) for k in ('near_ticks','near_cells','dose','winner_changes','cf_l2','contact_changes')}
        arms[arm]['max_mass_error']=max(r['max_mass_error'] for r,v,w in rs);arms[arm]['diagnostic']=score(rd,np.stack([v for r,v,w in rs]),np.arange(3))
        print(seed,'challenge',arm,arms[arm],flush=True)
    reset();return dict(physical_ticks=ticks,fit_near_ticks=sum(r['near_ticks'] for r,v,w in fitrows),fit_near_cells=sum(r['near_cells'] for r,v,w in fitrows),training=training,arms=arms,gram_error=gram,rollback_exact=True,source_reference_only=True)

def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        start=clock(c);a=control(c,seed,fp);assert clock(c)==start;print(seed,'same cohort',a,flush=True)
        b=challenge(c,seed,fp);return dict(seed=seed,runtime=runtime_package_sha256(ROOT),cohort=a,challenge=b)
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
