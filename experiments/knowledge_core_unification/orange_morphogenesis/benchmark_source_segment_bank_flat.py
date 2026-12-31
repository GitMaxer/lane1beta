"""M138 real warm Flat source-qualified rich segment bank.
Train base A and zero extra B physical afferents. Only verified chart
route activates extra conductance. Native exact reference, real source
correction M-only refresh and revoked route stock withdrawal.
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
from .goal_context_owner import transition_source
from .goal_chart_correction import correct
from .goal_field_receipt import admit
from .benchmark_goal_chart_correction import repeats
from .local_dendritic_intervention import unit,pin
from .branch_local_credit import train_branch,measured_voltage
from .benchmark_learned_flat import expanded
from .layered_dendrite import grow_native,LayeredDendrite
from .compact_chart_guard import CompactChartGuard
from .protected_branch_solve import fit_protected_branch
from .source_segment_bank import SegmentBank
from .live_field_lease import physical_image,equal_image
from ziwago.organism.trainer_handoff import data_sha256

def run(core,seed,tr,te,info,ev,repeat):
    o,r=info['owner'],info['registry'];rows=info['evidence'];kw=dict(expected_owner=o.digest(),expected_registry=r.digest());auth0=GenerationAuthority(o,r,**kw);pp=auth0.prepare_binding(seed);src={v['source']:k for k,v in ev.items()}
    for q in tr+te:
        b=auth0.bind_field(q['receipt'],q['raw'],q['cue'],expected_plan=pp,expected_receipt=q['receipt'].digest());assert b is not None;q['chart']=b.chart;q['field']=np.asarray(b.field)
    A=[q for q in tr if q['chart'][1]!='standing'];B=[q for q in tr if q['chart'][1]=='standing'];Ah=[q for q in te if q['chart'][1]!='standing'];Bh=[q for q in te if q['chart'][1]=='standing']
    if min(map(len,(A,B,Ah,Bh)))<2:return dict(seed=seed,qualified=False,counts=list(map(len,(A,B,Ah,Bh))))
    scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in tr],.90))
    def gain(x):return max(1e-8,2.*min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def eg(x):return max(1e-8,min(np.linalg.norm(x)/max(scale,1e-12),1.))
    def aff(q,x):return torch.from_numpy(np.concatenate((q['cue'],gain(x)*unit(x)*np.linalg.norm(q['cue']))).astype(np.float32))[None,:]
    def extra(q,x):return torch.cat((aff(q,x),torch.from_numpy((eg(x)*unit(x)*np.linalg.norm(q['cue'])).astype(np.float32))[None,:]),dim=1)
    core.learning_enabled=False;core.life.learning_enabled=False;core.spiking_language_loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
    warm_spikes=0.
    for phrase in ("standing","sitting","lying","move from standing to sitting","move from sitting to lying","stand up from lying","sit up from lying","stand up from sitting"):
        x=core.compute_stimulus_vec64(core.encode_text(phrase))
        for _ in range(8):warm_spikes+=float(core._single_tick_cortical_step(x,hippocampal_learning_override=False).zone_spikes.detach().float().sum())
    def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
    base=core.export_runtime_state();root=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();python_rng=random.getstate();columns=core.moe_cortex.columns;stock=[c.dendrite for c in columns]
    def restore():
        for c,d in zip(columns,stock):c.dendrite=d
        core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(python_rng);assert digest()==root
    states=[];segments=[];fits=[];vm0=[];vm1=[];local=0;physical=0
    for i,d in enumerate(stock):
        init=expanded(d,256,seed+138031+i);teacher=deepcopy(init);g=torch.Generator().manual_seed(seed+138131+i);teacher.w_syn[:,64:]=torch.randn(teacher.w_syn[:,64:].shape,generator=g)*(.9/(256/teacher.k)**.5)*(torch.arange(teacher.k)[:,None]==teacher.mask[64:][None,:])
        t={id(q):measured_voltage(teacher,aff(q,q['teacher'])) for q in tr+te};local+=len(t)
        for _ in range(36):
            for q in A:train_branch(init,aff(q,q['field']),t[id(q)],eta=.02);local+=1
        w=init.w_syn.clone();states.append((init.mask[64:].clone(),w[:,64:].clone()))
        grow=grow_native(init,seed+138231+i);xs=[extra(q,q['field']) for q in B];ys=[t[id(q)] for q in B];g=CompactChartGuard(grow,[torch.zeros_like(xs[0])],source_pin=pp,protected_prefix=320)
        vm0.extend(float((measured_voltage(init,aff(q,q['field']))-t[id(q)]).square().mean()) for q in Bh);local+=len(Bh)
        fit=fit_protected_branch(grow,xs,ys,g,expected_source=pp);fits.append(fit);local+=fit['local_evals']
        assert torch.equal(w,grow.w_syn[:,:320]);segments.append((grow.mask[320:].clone(),grow.w_syn[:,320:].clone()))
        vm1.extend(float((measured_voltage(grow,extra(q,q['field']))-t[id(q)]).square().mean()) for q in Bh);local+=len(Bh)
    # One witnessed receipt per canonical admitted chart, including base and extra.
    aliases={}
    for q in tr:
        aliases.setdefault(q['chart'],(q['receipt'],q['raw'],q['cue'],0 if q['chart'][1]=='standing' else None))
    selected=[]
    for q in Ah:
        if q['chart'] in aliases:selected.append((q,None));break
    for q in Bh:
        if q['chart'] not in aliases:continue
        old=next((x for x in rows if x.digest() in q['receipt'].proof and x.role=='transition_fit' and src[x.group] in repeat),None)
        if old is not None:selected.append((q,old))
        if len(selected)>=3:break
    ticks=8
    def collect(q,lease=None):
        nonlocal physical
        s=[];m=[];v=[];x=torch.as_tensor(q['cue'],dtype=core.moe_cortex.w_router.dtype)
        for _ in range(ticks):
            if lease is not None:assert lease.enforce(q['raw'],q['cue'])
            z=core._single_tick_cortical_step(x,hippocampal_learning_override=False);s.append(z.zone_spikes.detach().float().cpu().contiguous().numpy().reshape(-1).copy());m.append(z.mesh_activity.detach().float().cpu().contiguous().numpy().reshape(-1).copy());v.append(np.concatenate([c.dendrite.branch_v.detach().float().cpu().numpy().ravel().copy() for c in columns]))
        physical+=ticks;return tuple(np.stack(a) for a in (s,m,v))
    def same(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
    def install_ref(field,slot,images=None):
        for i,(c,d) in enumerate(zip(columns,stock)):
            ref=d if images is None else deepcopy(d)
            if images is not None:
                for k,v in images[i].items():setattr(ref,k,deepcopy(v))
            x=torch.as_tensor(field,dtype=ref.w_syn.dtype)
            c.dendrite=LayeredDendrite(ref,x,seed=seed+138031+i,gain=gain(field),pretrained=states[i],extra=None if slot is None else x,extra_gain=eg(field),extra_seed=seed+138231+i,extra_pretrained=None if slot is None else segments[i])
    results=[]
    try:
        for q,old in selected:
            restore();auth=GenerationAuthority(o,r,**kw);bank=SegmentBank(auth,seed,states,(segments,),tuple(aliases.values()));lease=bank.install(columns,q['receipt'],q['raw'],q['cue'],seed=seed+138031,gain=gain(q['field']),extra_gain=eg(q['field']));assert lease is not None
            first=collect(q,lease);image=[physical_image(c.dendrite) for c in columns];slot=lease.slot
            if old is not None:
                obs=repeat[src[old.group]];new=transition_source(obs['source'],old.participant,old.role,old.state,old.goal,obs['before'],obs['after']);oo,rr,_,proof=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest());auth.correct(rows,old.group,new,expected_pin=auth.pin(),expected_old_source=old.digest());nr=admit(oo,rr,q['raw'],q['cue'],expected_owner=oo.digest(),expected_registry=rr.digest());assert nr is not None
                theta=[(pin(c.dendrite.w_syn),pin(c.dendrite.extra_w)) for c in columns]
                # Actual current bound field, same source route.
                b=bank.qualify(nr,q['raw'],q['cue'])[2];f=np.asarray(b.field)
                assert lease.refresh(nr,q['raw'],q['cue'],gain=gain(f),extra_gain=eg(f)) and theta==[(pin(c.dendrite.w_syn),pin(c.dendrite.extra_w)) for c in columns] and all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(image,columns))
                post=collect(q,lease);refresh=True
            else:
                group=next(v.group for v in rows if v.digest() in q['receipt'].proof and v.role=='transition_fit');auth.revoke(group)
                assert not lease.enforce(q['raw'],q['cue']);assert all(c.dendrite is d for c,d in zip(columns,stock)) and all(equal_image(a,physical_image(c.dendrite)) for a,c in zip(image,columns))
                post=collect(q);refresh=False;f=None
            restore();install_ref(q['field'],slot);first_ref=collect(q);img=[physical_image(c.dendrite) for c in columns]
            if refresh:install_ref(f,slot,img)
            else:
                for c,d,i in zip(columns,stock,img):
                    new=deepcopy(d)
                    for k,v in i.items():setattr(new,k,deepcopy(v))
                    c.dendrite=new
            post_ref=collect(q)
            results.append(dict(chart=list(q['chart']),active_extra=slot is not None,refreshed=refresh,old_prefix_exact=same(first,first_ref),post_reference_exact=same(post,post_ref),field_changed=bool(f is not None and not np.array_equal(f,q['field']))))
        return dict(seed=seed,qualified=True,counts=list(map(len,(A,B,Ah,Bh))),evaluated=len(results),fits=fits,new_voltage_before=float(np.mean(vm0)),new_voltage_after=float(np.mean(vm1)),physical_ticks=physical,local_branch_ticks=local,warm_ticks=64,warm_spikes=warm_spikes,rollback_exact=True,results=results)
    finally:restore()

if __name__=='__main__':
    from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();torch.set_num_threads(1);path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);reps=repeats(path,ev);out=json.loads(a.out.read_text()).get('panels',[]) if a.resume and a.out.exists() else []
    for seed in (86101,107101):
        if any(z['seed']==seed for z in out):continue
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);native=Native(a.assets,seed);tr,te,info=patterns(seed,256,'strict',ev,users,native);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:z=run(core,seed,tr,te,info,ev,reps);out.append(z);print(z,flush=True)
        finally:core.close()
        a.out.write_text(json.dumps(dict(scope='native source-qualified physical segment routing, extra-only learning, exact M-only correction and stock withdrawal',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out,complete=len(out)==2),indent=2,sort_keys=True)+'\n')
