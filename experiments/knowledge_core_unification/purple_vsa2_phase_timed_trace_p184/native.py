import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_alias_common_hkb_p140.fixture import fixture
from ..purple_vsa2_domain_alias_p139.alias import Aware
from ..purple_vsa2_context_sense_p124.sense import Compiled
from ..purple_vsa2_source_plan_p146.plan import Plan
from ..purple_vsa2_compositional_source_p113.native import capture
from ..purple_vsa2_compositional_source_p113.composition import Observation,Memory,point
from ..purple_vsa2_context_sense_p124.native import DOMAINS
from ..purple_vsa2_discourse_trace_p177.trace import event,code
from ..purple_vsa2_relative_trace_p179.relative import Relative,read
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from ..hmce.vsa2_projector.role_orientation import ASSETS
from ..blue_distributed_tangent.gram_sham import compile_sham
from ..global_merge.native_memory_response import unit
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
SEEDS=(10861,10869,10871)
NAMES=('Talia','Selena','Lucian','Hector','Otto','Nora','Mila','Zara','Ari','Ruth','Tomas')
AGENTS=NAMES[:4]
LAYERS=('router','gate','spikes','mesh','l5')
def run(core,seed,torch):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    G,L,D,S,M,J,A=fixture(core);aware=Aware(Compiled(M,512,seed),A);pins=(G.digest,L.digest,D.digest,S.digest,J.digest,aware.pin);P=Plan(G,L,D,S,J,aware,pins);N=Memory();R=Memory();namevec={}
    for i,name in enumerate(NAMES):
        vv=[]
        for j,b in enumerate(('Frederick','Cassandra')):
            _,v,sp,h=capture(core,name,b,'met','.');a,c=sp[0];view=tuple(point(t) for t in v[a:c]);N=N.write(Observation(h,f'p180-name-{i}-{j}','predicate',view,name),expected_digest=N.digest);vv.append(np.mean(view,axis=0))
        namevec[name]=unit(np.mean(vv,axis=0))
    for j,b in enumerate(('Benjamin','Seraphina')):
        _,v,sp,h=capture(core,'the previous agent',b,'met','.');a,c=sp[0];R=R.write(Observation(h,f'p180-ref-{j}','predicate',tuple(point(t) for t in v[a:c]),'previous-agent'),expected_digest=R.digest)
    used_s=set(G.sources);used_g=set(G.groups)
    for mem in (L,D,S,J,M,N,R):
        for r in mem.rows:assert r.source not in used_s and r.group not in used_g;used_s.add(r.source);used_g.add(r.group)
    for r in A.rows:assert r.source_a not in used_s and r.source_b not in used_s and r.group not in used_g;used_s.update((r.source_a,r.source_b));used_g.add(r.group)
    traces=[]
    for actor in AGENTS:
        past=[]
        for i,(a,b) in enumerate((('Ruth','Mila'),('Zara','Ari'),('Tomas','Nora'),(actor,'Nora'))):
            _,v,sp,h=capture(core,a,b,'called',DOMAINS['contact'][1]+'.');past.append(event(P,N,v,sp,ContextReceipt.from_observation('plain',h,v,sp),h,i))
        traces.append(Relative.compile(tuple(past),NAMES,256,seed,16,tuple(x.source for x in past)))
    qv=[];cv=[];iv=[];source_pins=[]
    for i in range(4):
        a,b=('the previous agent','Otto') if i<2 else ('Otto','the previous agent');mid='called' if i<2 else 'was phoned by';text,v,sp,h=capture(core,a,b,mid,DOMAINS['contact'][i%2]+'.');rec=ContextReceipt.from_observation('plain',h,v,sp);q=core.compute_stimulus_vec64(core.encode_text(text)).detach().float().cpu().contiguous().numpy().reshape(64).astype(float);norm=np.linalg.norm(q);row=[];r0=[];r1=[]
        for j,T in enumerate(traces):
            r=read(T,P,N,R,v,sp,rec,h,expected_trace=T.pin,expected_names=N.digest,expected_refs=R.digest,ordinal=4);assert r.status=='hypothesis_only' and r.actor==AGENTS[j] and r.patient=='Otto' and not r.fact_authority
            x=namevec[r.actor]*code(seed,64,'physical-role','agent');y=namevec[r.patient]*code(seed,64,'physical-role','patient');row.append(q);r0.append(unit(x+y)*norm);r1.append(unit(namevec[r.actor]+namevec[r.patient])*norm);source_pins.append((h,T.pin))
        qv.append(row);cv.append(r0);iv.append(r1)
    qv=np.asarray(qv);cv=np.asarray(cv);iv=np.asarray(iv);rotation,rank,dim=compile_sham(qv.reshape(-1,64),seed+70199);sham=cv@rotation.T
    def rep(v,n):return np.repeat(v[:,:,None,:],n,axis=2)
    arms={'stock':rep(qv,12),'direct':rep(cv,12),'early':np.concatenate((rep(cv,2),rep(qv,10)),axis=2),'adaptive':rep(qv,12),'identity':rep(qv,12),'sham':rep(qv,12)}
    core.life.training_active=False
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();pin=digest();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();clocks=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick));ticks=0
    def restore():
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert digest()==pin
    response={};schedules={};triggered=0;events={}
    for mode,arr in arms.items():
        z={k:[] for k in LAYERS};mode_events=[]
        for ri,row in enumerate(arr):
            groups={k:[] for k in LAYERS}
            for ji,seq in enumerate(row):
                restore();out={k:[] for k in LAYERS};chosen=[];prior=False;ev=[]
                for ti,v0 in enumerate(seq):
                    v=v0
                    if mode=='adaptive':
                        need=2-len(chosen);trigger=need>0 and prior;fill=need>0 and 12-ti==need
                        if trigger or fill:chosen.append(ti);triggered+=int(trigger);v=cv[ri,ji]
                    elif mode in ('identity','sham') and ti in schedules[ri,ji]:v=iv[ri,ji] if mode=='identity' else sham[ri,ji]
                    x=torch.as_tensor(v,dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device);r=core.life.tick(core,x,token_event=True,hippocampal_learning_override=False,capture_refractory_dwell=True);f=r.zone_event_frames[-1]
                    rows=f.refractory_dwell_by_zone or {};q=0;zonal=int((f.mesh_final_source>=0).sum());raw=int(f.spikes_by_zone.count_nonzero())
                    for cid in f.active_zone_ids:
                        a=rows.get(cid,rows.get(str(cid)));assert a and a['valid'] and a['tick_id']==f.tick_id;q+=int(a['qualifying_count'])
                    prior=q>0 and zonal==0;ev.append((q,zonal,raw))
                    for k,t in (('router',f.router_input),('gate',r.gating_weights),('spikes',r.zone_spikes),('mesh',r.mesh_activity),('l5',r.combined_l5_drive)):out[k].append(t.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
                if mode=='adaptive':assert len(chosen)==2;schedules[ri,ji]=tuple(chosen)
                mode_events.append(ev);assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(clocks[0]+12,clocks[1]+12);ticks+=12
                for k,v in out.items():groups[k].append(np.stack(v))
            for k,v in groups.items():z[k].append(v)
        response[mode]={k:np.asarray(v) for k,v in z.items()};events[mode]=mode_events;print(seed,mode,ticks,triggered,flush=True)
    arr=rep(qv,12);sh=rep(qv,12)
    for (i,j),where in schedules.items():arr[i,j,list(where)]=cv[i,j];sh[i,j,list(where)]=sham[i,j]
    a,b=arr.reshape(-1,64),sh.reshape(-1,64);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<=1e-9
    stats={}
    for mode,out in response.items():
        stats[mode]={}
        for k,r in out.items():
            z=r.reshape(4,4,-1);dp=response['direct'][k].reshape(4,4,-1);centres=dp[:2].mean(0);correct=wrong=refused=0
            for row in z[2:]:
                for j,v in enumerate(row):
                    dr=((centres-v)**2).sum(-1)
                    if (k=='spikes' and np.linalg.norm(v)<=1e-12) or np.sort(dr)[1]-np.sort(dr)[0]<=1e-12:refused+=1
                    elif np.argmin(dr)==j:correct+=1
                    else:wrong+=1
            stats[mode][k]=dict(correct=correct,wrong=wrong,refused=refused,eventful_frames=int(np.count_nonzero(np.linalg.norm(r[2:],axis=-1)>1e-12)),sha256=sha256(r.astype('<f4').tobytes()).hexdigest())
    restore();gate=triggered>0 and all(stats['adaptive'][k]['correct']>=6 and stats['adaptive'][k]['correct']>=stats['sham'][k]['correct']+2 and stats['adaptive'][k]['correct']>stats['identity'][k]['correct'] and stats['adaptive'][k]['wrong']<=stats['sham'][k]['wrong'] for k in ('mesh','spikes')) and any(stats['adaptive'][k]['correct']>stats['early'][k]['correct'] for k in ('mesh','spikes'))
    return dict(seed=seed,ticks=ticks,owner_pin=pin,source_pins=sha256(repr(source_pins).encode()).hexdigest(),gram=gram,metrics=stats,rollback=True,gate=gate,triggered=triggered,schedules=[list(schedules[i,j]) for i in range(4) for j in range(4)],events=events)
def main():
    import torch
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args()
    for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
    runtime=runtime_package_sha256(Path(__file__).resolve().parents[3]);assert runtime==('87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71',233)
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    core=Flat(a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:r=run(core,a.seed,torch);a.out.write_text(json.dumps(dict(scope='P184_phase_timed_trace',runtime=runtime,assets=ASSETS,seeds={str(a.seed):r}),indent=2,sort_keys=True,allow_nan=False)+'\n')
    finally:core.close()
if __name__=='__main__':main()
