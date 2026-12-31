"""M91 native warmed Flat, equal-rich-slot grouped physical microfields.
physical contrasts. No direct Mesh read to generate answer. Detached
reversible full-runtime diagnostic; TRAIN teacher real HAPT raw effect.
"""
from pathlib import Path
import argparse,json,random
from copy import deepcopy
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .real_goal_sensor_patterns import patterns
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import measured_voltage,train_branch,recode_tree
from .benchmark_learned_flat import expanded
from .widened_dendrite import WidenedDendrite
from .grouped_dendritic_field import GroupedDendrites
from .grouped_widened_dendrite import GroupedWidenedDendrite
from ziwago.organism.trainer_handoff import data_sha256
GAIN=2.
def native(core,seed,width,train,held,perm,sign,*,compare_prepared=False):
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    # Fixed predeclared source phrase history, same for all physical arms.
    # Actual native stimulus/temporal encoder and full one-tick route, no
    # learning and no selection based on held response.
    warm_phrases=("standing","sitting","lying","move from standing to sitting",
                  "move from sitting to lying","stand up from lying",
                  "sit up from lying","stand up from sitting")
    warm_ticks=0;warm_spikes=0.;warm_nonzero=0
    before_warm=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    for phrase in warm_phrases:
        stimulus=core.compute_stimulus_vec64(core.encode_text(phrase))
        for _ in range(8):
            out=core._single_tick_cortical_step(stimulus,hippocampal_learning_override=False)
            x=float(out.zone_spikes.detach().float().sum());warm_spikes+=x;warm_nonzero+=int(x>0);warm_ticks+=1
    assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(before_warm[0]+warm_ticks,before_warm[1]+warm_ticks)
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr);assert digest()==root
    start=(int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))
    available=[(a,b) for i,a in enumerate(held) for b in held[:i] if a['subject']==b['subject'] and a['goal']==b['goal'] and a['actual_before']!=b['actual_before']]
    selected=available[:4]
    if not selected:return dict(qualified=False,reason='no admitted contrast pairs',available_pairs=len(available))
    pairs=[p for pair in selected for p in pair];assert all(np.array_equal(a['cue'],b['cue']) for a,b in selected)
    groups=4;nw=width//groups;rng=np.random.default_rng(seed+87000);perm=np.concatenate([i+rng.permutation(nw) for i in range(0,width,nw)]);sign=rng.choice((-1.,1.),size=width)
    for r in train+held:r['sham']=r['bound'][perm]*sign;r['aligned']=r['sham']
    scale=float(np.quantile([np.linalg.norm(r['teacher']) for r in train],.90))
    def gain(z):return max(1e-8,GAIN*min(np.linalg.norm(z)/max(scale,1e-12),1.))
    def raw_input(cue,z):return torch.from_numpy(np.concatenate((cue,gain(z)*unit(z)*np.linalg.norm(cue))).astype(np.float32))[None,:]
    arms=('bound0','bound','flat','sham','aligned','target_only','state_only')
    branches=0;states={k:[] for k in ('teacher',)+arms};voltage={k:[] for k in arms}
    diagnostic=True;opponent=False
    # Actual stock topology is copied to each local learning owner; no writes
    # to the live Flat before physical tick. Teacher extra weights independent.
    for cid,d in enumerate(stock):
        init=expanded(d,width,seed+35031+cid);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+35131+cid);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(width/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        gt=GroupedDendrites(teacher,groups)
        def local(tree,row,kind):return [measured_voltage(d,x) for d,x in zip(tree.groups,tree.split(raw_input(row['cue'],row[kind])))]
        targets=[local(gt,r,'teacher') for r in train];truth=[local(gt,r,'teacher') for r in pairs];branches+=groups*(len(train)+len(pairs))
        states['teacher'].append((teacher.mask[64:].clone(),teacher.w_syn[:,64:].clone()))
        for mode in arms:
            tree=GroupedDendrites(init,groups);field='bound' if mode=='bound0' else mode
            if mode=='aligned':tree.groups=[recode_tree(d,perm[g*nw:(g+1)*nw]-g*nw,sign[g*nw:(g+1)*nw]) for g,d in enumerate(tree.groups)]
            if mode!='bound0':
                xs=[tree.split(raw_input(r['cue'],r[field])) for r in train]
                for epoch in range(18):
                    for xx,yy in zip(xs,targets):
                        for d0,x,y in zip(tree.groups,xx,yy):train_branch(d0,x,y,eta=.02);branches+=1
            vals=[local(tree,r,field) for r in pairs];branches+=groups*len(vals);voltage[mode].append(float(np.mean([float((a-b).square().mean()) for aa,bb in zip(vals,truth) for a,b in zip(aa,bb)])))
            assert all(torch.equal(t.w_syn[:,:64],d.w_syn) for t in tree.groups)
            states[mode].append((torch.cat([t.mask[64:] for t in tree.groups]),torch.cat([t.w_syn[:,64:] for t in tree.groups],dim=1)))
    assert digest()==root
    a=np.stack([raw_input(r['cue'],r['bound']).numpy().ravel().astype(float) for r in train+pairs]);b=np.stack([raw_input(r['cue'],r['sham']).numpy().ravel().astype(float) for r in train+pairs]);gram=float(np.max(abs(a@a.T-b@b.T)));assert gram<1e-5
    ticks=16;total=0;timings=[]
    def dendrite_pins(d):
        fields=('mask','w_syn','alpha','w_branch_cascade','w_apical_gate');trees=(d,)+tuple(d.microfields.groups) if hasattr(d,'microfields') else (d,)
        return tuple(pin(getattr(t,k)) for t in trees for k in fields)
    def run(row,mode,centered=False,opponent_mode=False,prepared=False):
        nonlocal total
        restore();theta=[];field='bound' if mode=='bound0' else mode
        if mode!='stock':
            for i,c in enumerate(columns):
                cls=GroupedWidenedDendrite
                if prepared:
                    from .prepared_grouped_dendrite import PreparedGroupedDendrite
                    cls=PreparedGroupedDendrite
                if opponent_mode:
                    from .opponent_dendrite import OpponentDendrite
                    cls=OpponentDendrite
                c.dendrite=cls(c.dendrite,torch.as_tensor(row[field],dtype=c.dendrite.w_syn.dtype),seed=seed+35031+i,gain=gain(row[field]),pretrained=states[mode][i])
                if centered:c.dendrite.center_basal_drive=True
                theta.append(dendrite_pins(c.dendrite))
        s=[];m=[];router=[];bv=[];ba=[];sv=[];x=torch.as_tensor(row['cue'],dtype=core.moe_cortex.w_router.dtype,device=core.moe_cortex.w_router.device)
        from time import perf_counter
        elapsed=0.
        for _ in range(ticks):
            t0=perf_counter();out=core._single_tick_cortical_step(x,hippocampal_learning_override=False);elapsed+=perf_counter()-t0;f=out.zone_event_frames[-1];s.append(out.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(out.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());router.append(f.router_input.detach().float().cpu().contiguous().numpy().reshape(-1).copy())
            if diagnostic:
                bv.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]));ba.append(np.concatenate([c.dendrite._last_branch_act.detach().float().cpu().numpy().ravel().copy() for c in columns]));sv.append(np.concatenate([c.pyr.v_s.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        if mode!='stock':assert theta==[dendrite_pins(c.dendrite) for c in columns]
        assert (int(core.chemistry.tick),int(core.moe_cortex.global_clock_tick))==(start[0]+ticks,start[1]+ticks);total+=ticks;timings.append(elapsed);result=(np.stack(s),np.stack(m),np.stack(router));return result+(np.stack(bv),np.stack(ba),np.stack(sv)) if diagnostic else result
    try:
        def evaluate(centered,opponent_mode=False):
            truth=[run(r,'teacher',centered,opponent_mode) for r in pairs];ts=np.stack([r[0] for r in truth]);tm=np.stack([r[1] for r in truth]);dt=ts[::2]-ts[1::2];dm=tm[::2]-tm[1::2];result={}
            for mode in arms+('stock',):
                rows=[run(r,mode,centered,opponent_mode) for r in pairs];s=np.stack([r[0] for r in rows]);m=np.stack([r[1] for r in rows]);d=s[::2]-s[1::2];q=m[::2]-m[1::2]
                result[mode]=dict(spike_hamming=float(np.mean(s!=ts)),mesh_mse=float(np.mean((m-tm)**2)),contrast_spike_mse=float(np.mean((d-dt)**2)),contrast_mesh_mse=float(np.mean((q-dm)**2)),first_router_equal=sum(int(np.array_equal(a[2][0],b[2][0])) for a,b in zip(rows,truth)),same_goal_first_router_equal=sum(int(np.array_equal(rows[j][2][0],rows[j+1][2][0])) for j in range(0,len(rows),2)),student_distinct=sum(int(bool(np.any(a))) for a in d),teacher_distinct=sum(int(bool(np.any(a))) for a in dt),local_voltage_mse=float(np.mean(voltage[mode])) if mode in voltage else None)
                if diagnostic:
                    for i,k in ((3,'branch_v'),(4,'branch_act'),(5,'soma_v')):
                        x=np.stack([r[i] for r in rows]);y=np.stack([r[i] for r in truth]);xd=x[::2]-x[1::2];yd=y[::2]-y[1::2]
                        result[mode][k]=dict(teacher_contrast_rms=float(np.sqrt(np.mean(yd*yd))),student_contrast_rms=float(np.sqrt(np.mean(xd*xd))),contrast_error=float(np.mean((xd-yd)**2)))
            return result
        result=evaluate(False);centered_result=None;opponent_result=None
        a=run(pairs[0],'stock');b=run(pairs[0],'stock');assert all(np.array_equal(x,y) for x,y in zip(a,b));out=dict(qualified=True,width=width,groups=groups,rich_slots=width*stock[0].k,warm_ticks=warm_ticks,warm_spikes=warm_spikes,warm_eventful_ticks=warm_nonzero,train=len(train),held=len(held),available_pairs=len(available),evaluated_pairs=len(selected),scale=scale,physical_ticks=total,local_branch_ticks=branches,whole_gram_delta_float32=gram,rollback_exact=True,withdraw_candidate_stock_bypass_exact=True,arms=result)
        if compare_prepared:
            exact=0;baseline=[];prepared=[]
            for i,r in enumerate(pairs):
                for mode in ('teacher','bound'):
                    runs={}
                    for fast in ((False,True) if i%2 else (True,False)):
                        runs[fast]=run(r,mode,prepared=fast);(prepared if fast else baseline).append(timings[-1])
                    assert all(np.array_equal(x,y) for x,y in zip(runs[False],runs[True]));exact+=1
            out['prepared_comparison']=dict(exact=exact,total=len(baseline),baseline_s=baseline,prepared_s=prepared,median_ratio=float(np.median(np.asarray(baseline)/np.asarray(prepared))),physical_ticks=2*exact*ticks)
            out['physical_ticks']=total
        if centered_result is not None:out['centered_arms']=centered_result
        if opponent:out['opponent_arms']=opponent_result
        return out
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--compare-prepared',action='store_true');a=p.parse_args();torch.set_num_threads(1);out={}
    events,users=load(a.assets/'hapt'/'hapt.zip')
    for seed,width in ((77101,256),(77111,512)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);n=Native(a.assets,seed)
        tr,te,info=patterns(seed,width,'standard',events,users,n);assert tr and te
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:
            r=native(core,seed,width,tr,te,info['perm'],info['sign'],compare_prepared=a.compare_prepared);r.update(train_route=info['train'],held_route=info['held']);out[str(seed)]=r;print(seed,r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual warm native Flat grouped microfields, same M85 source data and rich slot budget, unchanged cue, actual native physical path',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,seeds=out),indent=2,sort_keys=True)+'\n')
