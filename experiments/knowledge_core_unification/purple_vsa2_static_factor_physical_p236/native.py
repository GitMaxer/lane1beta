import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_alias_geometry_p143.geometry import project,carrier
from ..purple_vsa2_native_acquisition_p132.native import OLD,test_rows
from ziwago.app.data import TokenizedDialogPair
from ..purple_vsa2_fine_grain_checksum_p213.native import check_code
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_compositional_source_p113.native import capture
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..purple_vsa2_resonator_p192.resonator import bipolar
from ..purple_vsa2_fine_grain_checksum_p213.native import fine_code
from ..blue_distributed_tangent.gram_sham import compile_sham
from ..global_merge.native_memory_response import unit
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(11593,11617)
LAYERS=('router','gate','spikes','mesh','l5');PAIRS=(('Talia','Nora'),('Nora','Talia'),('Lucian','Mila'),('Mila','Lucian'),('Velab','Velac'),('Velac','Velab'),('Velaa','Velaf'),('Velaf','Velaa'))
def run(core,seed,torch):
    core.online_learning_enabled=False;core.external_online_learning_allowed=False;core.spiking_language_loop.projector_optimizer='sgd';train_ticks=0
    for i in (1,2):
        pairs=[TokenizedDialogPair('p236-old-'+str(j),core.encode_text(p),core.encode_text(t),quality_reward_hint=2.) for j,(p,t) in enumerate(OLD)];before=int(core.chemistry.tick);core.train_wave_with_neuromodulator_reward(pairs,wave_idx=i,training_modules='spiking,hippocampus');train_ticks+=int(core.chemistry.tick)-before
    old=test_rows(core,OLD,torch);qualification=sum(r['free_correct'] for r in old);eval_ticks=sum(r['teacher']['physical_ticks']+r['free_physical_ticks'] for r in old)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.dialogue_writes_enabled=False
    G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);qrows=[];views=[];sources=[]
    for i in range(4):
        q0=[];c0=[]
        for a,b in PAIRS:
            x,y=(a,b) if i<2 else (b,a);mid=('called','phoned','was called by','was phoned by')[i];text,v,sp,h=capture(core,x,y,mid,DOMAINS['contact'][i%2]+'.');r=project(G,L,D,S,J,aware,v,sp,ContextReceipt.from_observation('plain',h,v,sp),expected_source=h,expected_pins=pins);assert r.status=='candidate_only';q=core.compute_stimulus_vec64(core.encode_text(text)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float);q0.append(q);c0.append(r);sources.append((h,r.source_pin))
        qrows.append(q0);views.append(c0)
    Q=np.asarray(qrows);assert all(all(x.canonical==y.canonical for x,y in zip(views[0],v)) for v in views[1:]);norm=np.linalg.norm(Q,axis=-1);canonical=np.stack([carrier(v.canonical)*n for v,n in zip([x for row in views for x in row],norm.reshape(-1))]).reshape(4,len(PAIRS),64);arms={'stock':Q,'canonical':canonical};rho,rank,dim=compile_sham(Q.reshape(-1,64),seed+75071)
    for w in (256,512):
        g=w//2;hh=w//4;rng=np.random.default_rng(seed+w+800011);R=[rng.normal(size=(64,g)) for _ in range(5)];static=rng.normal(size=(w,64));out=[]
        for row in views:
            single=[]
            for j,view in enumerate(row):
                v=np.frombuffer(view.canonical,dtype='<f8').reshape(5,64);code=np.prod(np.stack([np.concatenate((bipolar(x@r),fine_code(x,hh,seed,k),check_code(x,hh,seed,k))) for k,(x,r) in enumerate(zip(v,R))]),axis=0,dtype=np.int16);single.append(unit(code@static))
            out.append(single)
        X=np.asarray(out)*norm[:,:,None];sham=X@rho.T;assert np.max(abs(X.reshape(-1,64)@X.reshape(-1,64).T-sham.reshape(-1,64)@sham.reshape(-1,64).T))<1e-8;arms[str(w)]=X;arms['sham'+str(w)]=sham
    arms={k:np.repeat(x[:,:,None,:],8,axis=2) for k,x in arms.items()};assert all(np.allclose(np.linalg.norm(x,axis=-1),norm[:,:,None],atol=1e-7,rtol=0) for x in arms.values())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    response={}
    for mode,arr in arms.items():
        z={k:[] for k in LAYERS}
        for row in arr:
            zz={k:[] for k in LAYERS}
            for seq in row:
                restore();out={k:[] for k in LAYERS}
                for v in seq:
                    x=torch.as_tensor(v,dtype=core.moe_cortex.w_router.dtype);r=core._single_tick_cortical_step(x,hippocampal_learning_override=False);f=r.zone_event_frames[-1];mask=core.spiking_language_loop._final_zonal_source_mask(f);mesh=f.mesh_activity*mask.to(f.mesh_activity.dtype);sp=f.spikes_by_zone
                    for k,t in (('router',f.router_input),('gate',r.gating_weights),('spikes',sp),('mesh',mesh),('l5',r.combined_l5_drive)):out[k].append(t.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
                assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+8,clocks[1]+8);ticks+=8
                for k,v in out.items():zz[k].append(np.stack(v))
            for k,v in zz.items():z[k].append(v)
        response[mode]={k:np.asarray(v) for k,v in z.items()};print(seed,mode,ticks,flush=True)
    stats={}
    for mode,outputs in response.items():
        stats[mode]={}
        for k,r in outputs.items():
            z=r.reshape(4,len(PAIRS),-1);centres=z[:2].mean(0);correct=wrong=refused=0
            for row in z[2:]:
                for j,v in enumerate(row):
                    dr=((centres-v)**2).sum(-1)
                    if (k in ('spikes','mesh') and np.linalg.norm(v)<=1e-12) or np.sort(dr)[1]-np.sort(dr)[0]<=1e-12:refused+=1
                    elif np.argmin(dr)==j:correct+=1
                    else:wrong+=1
            stats[mode][k]=dict(correct=correct,wrong=wrong,refused=refused,eventful_frames=int(np.count_nonzero(np.linalg.norm(r[2:],axis=-1)>1e-12)),sha256=sha256(r.astype('<f4').tobytes()).hexdigest())
    restore();gate=any(all(stats[mode][k]['correct']>=max(stats[z][k]['correct'] for z in ('stock','canonical','sham'+mode))+2 for k in ('mesh','spikes')) for mode in ('256','512'));return dict(seed=seed,ticks=ticks,training_ticks=train_ticks,evaluation_ticks=eval_ticks,old_qualification=qualification,owner_pin=pin,source_pins=sha256(repr(sources).encode()).hexdigest(),metrics=stats,rollback=True,gate=gate)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P236_static_factor_physical',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
