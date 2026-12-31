"""M143: independent participant physical CAL determines segment reuse.
No held outcome selects the route. Same mask for fresh / reused segment;
all old chart analytic spans in extra coordinates, immutable 320 prefix.
Source-current SegmentBank drives native Flat, not a readout.
"""
import argparse,json,random
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .goal_generation_authority import GenerationAuthority
from .charted_field_binding import prepare
from .chart_span_guard import span_inputs
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import train_branch,measured_voltage
from .benchmark_learned_flat import expanded
from .layered_dendrite import grow_native,WidenedDendrite
from .compact_chart_guard import CompactChartGuard
from .protected_branch_solve import fit_protected_branch
from .source_segment_bank import SegmentBank
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,tr,te,info):
    o,r=info['owner'],info['registry'];kw=dict(expected_owner=o.digest(),expected_registry=r.digest());auth=GenerationAuthority(o,r,**kw);pp=auth.prepare_binding(seed);plan=prepare(o,r,namespace=seed,**kw)
    chartmap={(c.state,c.goal):c for c in o.charts};maps={(m.state,m.goal):m for m in plan.maps}
    for q in tr+te:
        b=auth.bind_field(q['receipt'],q['raw'],q['cue'],expected_plan=pp,expected_receipt=q['receipt'].digest());assert b is not None;q['chart']=b.chart;q['field']=np.asarray(b.field)
    k1=('lying','standing');k2=('sitting','standing')
    def split(rows):return ([q for q in rows if q['chart'][1]!='standing'],[q for q in rows if q['chart']==k1],[q for q in rows if q['chart']==k2])
    A,B,C=split(tr);Ah,Bh,Ch=split(te);counts=list(map(len,(A,B,C,Ah,Bh,Ch)))
    # Eligibility uses training only; report all independent held even if empty.
    cp=sorted({q['subject'] for q in C})
    if min(len(A),len(B))<2 or len(cp)<3:return dict(seed=seed,qualified=False,counts=counts,reason='insufficient independent TRAIN participants')
    calp=set(cp[-(2 if len(cp)>=4 else 1):]);F=[q for q in C if q['subject'] not in calp];K=[q for q in C if q['subject'] in calp]
    scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in A+B],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def eg(x):return max(1e-8,min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def aff(q,x):return torch.from_numpy(np.concatenate((q['cue'],gain(x)*unit(x)*np.linalg.norm(q['cue']))).astype(np.float32))[None,:]
    def extra(q,x):return torch.cat((aff(q,x),torch.from_numpy((eg(x)*unit(x)*np.linalg.norm(q['cue'])).astype(np.float32))[None,:]),dim=1)
    exact=[torch.cat((torch.zeros((1,256),dtype=torch.float64),x),dim=1) for x in span_inputs([chartmap[k1]],256,lambda c,z:maps[(c.state,c.goal)].encode(z),dtype=torch.float64,amplitude=1.)]
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for phrase in ("standing","sitting","lying","move from standing to sitting","move from sitting to lying","stand up from lying","sit up from lying","stand up from sitting"):
        x=core.compute_stimulus_vec64(core.encode_text(phrase))
        for _ in range(8):warm_spikes+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    local=physical=0;states=[];teachers=[];oldseg=[];reuse_seg=[];fresh_seg=[];rec=[];vol={'baseline':[],'fresh':[],'reuse':[]};scores={'fresh':[],'reuse':[]}
    def pair(t):return t.mask[320:].clone(),t.w_syn[:,320:].clone()
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+143031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+143131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t={id(q):measured_voltage(teacher,aff(q,q['teacher'])) for q in tr+te};local+=len(t)
        for _ in range(36):
            for q in A:train_branch(init,aff(q,q['field']),t[id(q)],eta=.02);local+=1
        w=init.w_syn.clone();states.append((init.mask[64:].clone(),w[:,64:].clone()));teachers.append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
        grow=grow_native(init,seed+143231+i);xb=[extra(q,q['field']) for q in B];g=CompactChartGuard(grow,[torch.zeros_like(xb[0])],source_pin=pp,protected_prefix=320)
        fit=fit_protected_branch(grow,xb,[t[id(q)] for q in B],g,expected_source=pp);local+=fit['local_evals'];oldseg.append(pair(grow))
        assert torch.equal(w,grow.w_syn[:,:320])
        for q in Ch:vol['baseline'].append(float((measured_voltage(init,aff(q,q['field']))-t[id(q)]).square().mean()));local+=1
        rs={}
        for mode in ('fresh','reuse'):
            def candidate():
                tree=deepcopy(grow) if mode=='reuse' else grow_native(init,seed+143231+i)
                guard=CompactChartGuard(tree,xb+exact,source_pin=pp,protected_prefix=320,basis_inputs=exact) if mode=='reuse' else CompactChartGuard(tree,[torch.zeros_like(xb[0])],source_pin=pp,protected_prefix=320)
                return tree,guard
            tree,guard=candidate()
            f=fit_protected_branch(tree,[extra(q,q['field']) for q in F],[t[id(q)] for q in F],guard,expected_source=pp);local+=f['local_evals']
            cal=[float((measured_voltage(tree,extra(q,q['field']))-t[id(q)]).square().mean()) for q in K];local+=len(cal);scores[mode].extend(cal)
            tree,guard=candidate()
            f2=fit_protected_branch(tree,[extra(q,q['field']) for q in C],[t[id(q)] for q in C],guard,expected_source=pp);local+=f2['local_evals'];assert torch.equal(w,tree.w_syn[:,:320])
            (reuse_seg if mode=='reuse' else fresh_seg).append(pair(tree))
            for q in Ch:vol[mode].append(float((measured_voltage(tree,extra(q,q['field']))-t[id(q)]).square().mean()));local+=1
            rs[mode]=dict(cal_loss=float(np.mean(cal)),fit=f,fitted=f2,free_slots=sum(len(ix)-basis.shape[0] for ix,_,basis,_,_ in guard.parts),old_local_max_delta=float(max(float((measured_voltage(tree,x)-measured_voltage(grow,x)).abs().max()) for x in xb)) if mode=='reuse' else None);local+=2*len(xb) if mode=='reuse' else 0
        rec.append(rs)
    selected='reuse' if np.mean(scores['reuse'])<=1.1*np.mean(scores['fresh']) else 'fresh'
    # Build unique source-witnessed assignments for each stage.
    alias={}
    for q in A+B+C:alias.setdefault(q['chart'],(q['receipt'],q['raw'],q['cue']))
    held=[q for q in Ah+Bh+Ch if q['chart'] in alias];oldcount=sum(q['chart']!=k2 for q in held)
    def bank(mode):
        slots=(tuple(oldseg),) if mode=='before' else (tuple(reuse_seg),) if mode=='reuse' else (tuple(oldseg),tuple(fresh_seg))
        route={k:(None if k[1]!='standing' else (None if k==k2 and mode=='before' else (1 if k==k2 and mode=='fresh' else 0))) for k in alias}
        return SegmentBank(auth,seed,states,slots,[(*alias[k],v) for k,v in route.items()])
    banks={m:bank(m) for m in ('before','reuse','fresh')}
    ticks=8
    def collect(q,mode):
        nonlocal physical
        restore()
        if mode=='teacher':
            for i,c in enumerate(columns):c.dendrite=WidenedDendrite(stock[i],torch.as_tensor(q['teacher'],dtype=stock[i].w_syn.dtype),seed=seed+143031+i,gain=gain(q['teacher']),pretrained=teachers[i])
            lease=None
        else:
            lease=banks[mode].install(columns,q['receipt'],q['raw'],q['cue'],seed=seed+143031,gain=gain(q['field']),extra_gain=eg(q['field']));assert lease is not None
        theta=[(pin(c.dendrite.w_syn),pin(c.dendrite.extra_w) if hasattr(c.dendrite,'extra_w') else '') for c in columns];s=[];m=[];v=[];x=torch.as_tensor(q['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            if lease is not None:assert lease.enforce(q['raw'],q['cue'])
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        assert theta==[(pin(c.dendrite.w_syn),pin(c.dendrite.extra_w) if hasattr(c.dendrite,'extra_w') else '') for c in columns];physical+=ticks
        return tuple(np.stack(a) for a in (s,m,v))
    try:
        traces={mode:[collect(q,mode) for q in held] for mode in ('teacher','before','reuse','fresh')};out={}
        newix=[i for i,q in enumerate(held) if q['chart']==k2];oldix=[i for i,q in enumerate(held) if q['chart']!=k2]
        for mode in ('before','reuse','fresh'):
            a=traces[mode];b=traces['before'];t=traces['teacher'];out[mode]=dict(old_spikes_exact=sum(np.array_equal(a[i][0],b[i][0]) for i in oldix),old_mesh_exact=sum(np.array_equal(a[i][1],b[i][1]) for i in oldix),old_voltage_max_delta=float(max((np.max(abs(a[i][2]-b[i][2])) for i in oldix),default=0)),new_spike_hamming=float(np.mean([np.mean(a[i][0]!=t[i][0]) for i in newix])) if newix else None,new_mesh_mse=float(np.mean([np.mean((a[i][1]-t[i][1])**2) for i in newix])) if newix else None,new_branch_mse=float(np.mean([np.mean((a[i][2]-t[i][2])**2) for i in newix])) if newix else None,new_local_voltage_mse=float(np.mean(vol['baseline' if mode=='before' else mode])) if newix else None,segments=2 if mode=='fresh' else 1)
        return dict(seed=seed,qualified=True,counts=counts,fit_participants=sorted(set(q['subject'] for q in F)),cal_participants=sorted(calp),old_held=oldcount,new_held=len(newix),selected=selected,cal_loss={m:float(np.mean(z)) for m,z in scores.items()},results=out,columns=rec,warm_ticks=64,warm_spikes=warm_spikes,physical_ticks=physical,local_branch_ticks=local,rollback_exact=True)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);ev,users=load(a.assets/'hapt'/'hapt.zip');out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    seeds=(86101,107101,110101,114101,117101)
    for seed in seeds:
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);native=Native(a.assets,seed);tr,te,info=patterns(seed,256,'strict',ev,users,native);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,tr,te,info);out.append(z);print(z,flush=True)
        finally:core.close()
        result=dict(scope='source-qualified native Flat physical-CAL segment reuse with entire prior chart span guard',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out,complete=len(out)==len(seeds));tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');tmp.replace(a.out)
