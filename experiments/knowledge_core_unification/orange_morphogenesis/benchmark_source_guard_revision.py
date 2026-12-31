"""M115 authorized source revision plus local physical learning.
Real HAPT repeat correction, current source/plan proof, unrelated chart
span protected. No stale guard or receipt can update weights. Independent
held participant physical evaluation, no speech/decoder updates.
"""
import argparse,json
from pathlib import Path
from copy import deepcopy
from hashlib import sha256
import numpy as np
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .receipt_goal_patterns import patterns
from .benchmark_goal_chart_correction import repeats
from .goal_context_owner import transition_source
from .goal_chart_correction import correct
from .goal_field_receipt import admit
from .goal_generation_authority import GenerationAuthority
from .local_dendritic_intervention import Receiver,unit,pin
from .branch_local_credit import train_branch,measured_voltage

@torch.no_grad()
def episode(rec,cue,x,ticks=16):
    rec.reset();before=rec.theta();s=[];m=[];v=[];q=torch.from_numpy(np.asarray(cue,np.float32))[None,:]
    for i in range(ticks):
        gates=[tree.step(inp,sp) for tree,inp,sp in zip(rec.trees,(q,x),rec.spikes)]
        rec.spikes=[pool.step(.8*g,rec.zero,rec.zero).s for pool,g in zip(rec.pools,gates)]
        f=rec.mesh.integrate(torch.stack(rec.spikes),torch.tensor([.5,.5]),None,i)
        s.append(torch.stack(rec.spikes).numpy().copy());m.append(f.activity.numpy().copy());v.append(rec.trees[1].branch_v.numpy().copy())
    assert before==rec.theta()
    return tuple(np.stack(a) for a in (s,m,v))

def run(seed,width,ev,users,repeat,n):
    tr,te,info=patterns(seed,width,'strict',ev,users,n);o,r=info['owner'],info['registry'];rows=info['evidence'];kw=dict(expected_owner=o.digest(),expected_registry=r.digest());inv=dict(r.rows);options={v['source']:k for k,v in ev.items()}
    auth0=GenerationAuthority(o,r,**kw);pp=auth0.prepare_binding(seed)
    qrows=tr+te;scale=float(np.quantile([np.linalg.norm(q['teacher']) for q in tr],.90))
    def physical(cue,z):return torch.from_numpy(np.concatenate((cue,2.*min(np.linalg.norm(z)/max(scale,1e-12),1.)*unit(z)*np.linalg.norm(cue))).astype(np.float32))[None,:]
    for q in qrows:
        b=auth0.bind_field(q['receipt'],q['raw'],q['cue'],expected_plan=pp,expected_receipt=q['receipt'].digest());assert b is not None
        q['chart']=b.chart;q['before_m']=np.asarray(b.field)
    rngseed=seed+115000;teacher=Receiver(width,rngseed);t=teacher.trees[1];t.w_syn[:,64:]=torch.randn(t.w_syn[:,64:].shape,generator=torch.Generator().manual_seed(rngseed+330019))*(.9/(width/t.k)**.5)*(torch.arange(t.k)[:,None]==t.mask[64:][None,:])
    for q in qrows:q['target']=measured_voltage(t,physical(q['cue'],q['teacher']))
    student=Receiver(width,rngseed);base=student.trees[1]
    for _ in range(36):
        for q in tr:train_branch(base,physical(q['cue'],q['before_m']),q['target'],eta=.02)
    frozen=base.w_syn.clone();result=[];physical_ticks=0;local_ticks=len(qrows)+36*len(tr)
    for c in o.charts:
        key=(c.state,c.goal);A=[q for q in tr if q['chart']!=key];B=[q for q in tr if q['chart']==key];Ah=[q for q in te if q['chart']!=key];Bh=[q for q in te if q['chart']==key]
        if min(map(len,(A,B,Ah,Bh)))<2 or len(set(q['subject'] for q in B))<2:continue
        old=next((x for x in rows if x.group in c.groups and x.role=='transition_fit' and options[x.group] in repeat),None)
        if old is None:continue
        rr=repeat[options[old.group]];new=transition_source(rr['source'],old.participant,old.role,old.state,old.goal,rr['before'],rr['after'])
        oo,nr,updated,proof=correct(o,r,rows,old.group,new,**kw,expected_old_source=old.digest());nk=dict(expected_owner=oo.digest(),expected_registry=nr.digest())
        auth=GenerationAuthority(o,r,**kw);p0=auth.pin();protected=[(a.state,a.goal) for a in o.charts if (a.state,a.goal)!=key]
        rec=Receiver(width,rngseed);tree=rec.trees[1];tree.w_syn=frozen.clone()
        guard0=auth.compile_chart_guard(tree,protected,[(q['receipt'],q['raw'],q['cue']) for q in A],namespace=seed,scale=scale)
        _,_,p1=auth.correct(rows,old.group,new,expected_pin=p0,expected_old_source=old.digest());assert p1.owner==nk['expected_owner'] and p1.registry==nk['expected_registry']
        ref={};plan=auth.prepare_binding(seed)
        for q in A+B+Ah+Bh:
            z=admit(oo,nr,q['raw'],q['cue'],**nk);assert z is not None
            b=auth.bind_field(z,q['raw'],q['cue'],expected_plan=plan,expected_receipt=z.digest());assert b is not None and b.chart==q['chart']
            if q['chart']!=key:assert np.array_equal(b.field,q['before_m'])
            ref[id(q)]=(z,np.asarray(b.field))
        q=B[0]
        try:guard0.step(tree,ref[id(q)][0],q['raw'],q['cue'],q['target'])
        except ValueError:pass
        else:raise AssertionError('stale guard accepted')
        assert torch.equal(tree.w_syn,frozen)
        guard=auth.compile_chart_guard(tree,protected,[(ref[id(q)][0],q['raw'],q['cue']) for q in A],namespace=seed,scale=scale)
        try:guard.step(tree,q['receipt'],q['raw'],q['cue'],q['target'])
        except ValueError:pass
        else:raise AssertionError('stale receipt accepted')
        assert torch.equal(tree.w_syn,frozen)
        qa=A[0]
        try:guard.step(tree,ref[id(qa)][0],qa['raw'],qa['cue'],qa['target'])
        except ValueError:pass
        else:raise AssertionError('protected chart update accepted')
        assert torch.equal(tree.w_syn,frozen)
        held=Ah+Bh
        truth=[episode(teacher,q['cue'],physical(q['cue'],q['teacher'])) for q in held];physical_ticks+=16*len(held)
        prior=[episode(rec,q['cue'],physical(q['cue'],ref[id(q)][1])) for q in held];physical_ticks+=16*len(held)
        prior_volts=[float((measured_voltage(tree,physical(q['cue'],ref[id(q)][1]))-q['target']).square().mean()) for q in held];local_ticks+=len(held)
        fit=guard.fit(tree,[(ref[id(q)][0],q['raw'],q['cue']) for q in B],[q['target'] for q in B],groups=[q['subject'] for q in B]);local_ticks+=fit['local_evals']
        after=[episode(rec,q['cue'],physical(q['cue'],ref[id(q)][1])) for q in held];physical_ticks+=16*len(held)
        post_volts=[float((measured_voltage(tree,physical(q['cue'],ref[id(q)][1]))-q['target']).square().mean()) for q in held];local_ticks+=len(held)
        def metrics(a,vs):
            return dict(voltage_mse=float(np.mean(vs)),spike_hamming=float(np.mean(np.stack([z[0] for z in a])!=np.stack([z[0] for z in truth[len(Ah):]]))),mesh_mse=float(np.mean((np.stack([z[1] for z in a])-np.stack([z[1] for z in truth[len(Ah):]]))**2)))
        assert torch.equal(frozen[:,:64],tree.w_syn[:,:64])
        result.append(dict(chart=list(key),counts=list(map(len,(A,B,Ah,Bh))),stale_guard_refused=True,stale_receipt_refused=True,protected_update_refused=True,unaffected_old_spikes_exact=sum(np.array_equal(a[0],b[0]) for a,b in zip(prior[:len(Ah)],after[:len(Ah)])),unaffected_old_mesh_exact=sum(np.array_equal(a[1],b[1]) for a,b in zip(prior[:len(Ah)],after[:len(Ah)])),unaffected_old_voltage_max_delta=float(max(np.max(abs(a[2]-b[2])) for a,b in zip(prior[:len(Ah)],after[:len(Ah)]))),before=metrics(prior[len(Ah):],prior_volts[len(Ah):]),after=metrics(after[len(Ah):],post_volts[len(Ah):]),fit=fit))
    return dict(seed=seed,width=width,corrections=result,physical_ticks=physical_ticks,local_branch_ticks=local_ticks)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);path=a.assets/'hapt'/'hapt.zip';ev,users=load(path);reps=repeats(path,ev);out=[]
    for seed,width in ((86101,256),(86111,512),(107101,256)):
        z=run(seed,width,ev,users,reps,Native(a.assets,seed));out.append(z);print(z,flush=True)
    a.out.write_text(json.dumps(dict(scope='actual repeat correction current source-authority guard plus participant-calibrated local physical credit; unrelated charts retained',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=out),indent=2,sort_keys=True)+'\n')
