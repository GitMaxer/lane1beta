"""Noncommitting native causal localization: whole owner vs one actual W."""
from __future__ import annotations
import torch
from native_flat_scope import require
from bridge_checkpoint import BridgeCheckpoint,_source
from behavior_transaction import state,checkpoint_receipt,equal,strict_gate
from local_margin_credit import CreditPolicy
from ziwago.organism.trainer_handoff import data_sha256,_runtime_digests,_require_native_owner_storage

PATH=('spiking_language_loop','w_projector')
def weight(s):return s[PATH[0]][PATH[1]]
def expected_hybrid(base,donor):
    # Shallow copy only the path; original checkpoints never mutated.
    s=dict(base);s[PATH[0]]=dict(base[PATH[0]]);s[PATH[0]][PATH[1]]=weight(donor)
    return data_sha256(s)

def delta_inventory(left,right):
    # First-level component receipt differences: diagnostic only, never
    # infer which changed field causes behavior from a digest difference.
    out={}
    def one(name,a,b):
        x=data_sha256(a);y=data_sha256(b)
        if x!=y:out[name]=dict(before=x,after=y)
    for k in sorted(set(left)|set(right)):
        if k not in left or k not in right:
            out[k]=dict(presence_changed=True);continue
        a,b=left[k],right[k]
        if k in ('core','moe_cortex','spiking_language_loop') and isinstance(a,dict) and isinstance(b,dict):
            for name in sorted(set(a)|set(b),key=str):
                path=k+'/'+str(name)
                if name not in a or name not in b:out[path]=dict(presence_changed=True)
                else:one(path,a[name],b[name])
        else:one(k,a,b)
    return dict(changed=out,count=len(out),interpretation='digest-difference inventory only; no individual causal claim')

def factors(core,br,cp):
    s=cp.snapshot;w=weight(s);live=core.spiking_language_loop
    require(live.projector_optimizer=='sgd' and live.projector_weight_decay==0 and w.shape==live.w_projector.shape and w.dtype==live.w_projector.dtype,'projector scope')
    require(tuple(live.token_ids)==tuple(range(50257)) and w.ndim==2 and w.shape[1]==50257,'fixed native vocabulary')
    return dict(owner_sha=cp.owner,other_sha=data_sha256(s,omit_paths=[PATH]),w_sha=data_sha256(w),shape=list(w.shape),dtype=str(w.dtype),
                sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace)

def teach(ex,r,sid,slot,old_max,dose=1.):
    core=ex.core;br=ex.bridge;A=tuple(r['A']);before=state(core,br);source=_source(br)
    old=ex.evaluate(A[:2],features_for=A[:2],max_tokens=old_max)
    require(ex.last_eval_verified and ex.last_eval_owner==before['owner_sha']and state(core,br)==before,'old witness owner changed')
    history=[];receipts=[]
    for old_sid,row in old.items():
        require(row['correct'] and all(m['cue_available']for m in row['mesh']),'pre A witness not correctly acquired')
        for ev in row['rows']:
            require(ev['eventful']and ev.get('target')==ev['winner']and 'feature'in ev,'old current native witness incomplete')
            t=torch.tensor(ev['feature'],dtype=core.spiking_language_loop.w_projector.dtype);col=core.spiking_language_loop.token_to_col[ev['target']]
            history.append((t,col));receipts.append(dict(source=old_sid,owner_sha=before['owner_sha'],feature_sha=ev['feature_sha'],feature=ev['feature'],scores_sha=ev['scores_sha'],target=ev['target'],target_margin=ev['target_margin'],prefix=ev['prefix'],frame_ticks=ev['frame_ticks'],position=ev['position']))
    p=CreditPolicy('diagnostic_zero'if dose==0 else 'waterfill',cap=64,freeze_history=True,guard_impl='sparse',audit_dense_limit=0,dose=dose);p.history=history
    l=ex.teach(sid,slot+len(r['lessons'])+1,p)
    l.update(wave=1,current_owner_before=before['owner_sha'],current_side_before=before['sidecar_sha'],captured_old_witnesses=receipts,current_old_correct={s:v['correct']for s,v in old.items()},current_old_observations={s:dict(output=v['output'],finish=v['finish'],onset_eventful=v['mesh'][0]['eventful'],onset_cue=v['mesh'][0]['cue_available'],onset_trace=v['mesh'][0]['trace_status'],onset_margin=v['rows'][0].get('target_margin'),onset_winner=v['rows'][0]['winner'])for s,v in old.items()},witness_read_ticks=sum(v['ticks']for v in old.values()))
    after=state(core,br);require(after['tick']-before['tick']==l['ticks']and _source(br)==source,'actual teacher clock/source mismatch')
    return l,before,after

def read(ex,r):
    core=ex.core;br=ex.bridge;before=state(core,br);source=_source(br)
    rows=ex.evaluate(tuple(r['A']),max_tokens=4)
    require(ex.last_eval_verified and ex.last_eval_owner==before['owner_sha'] and state(core,br)==before and _source(br)==source,'causal read modified state/authority')
    _,counts=strict_gate(rows,tuple(r['A']),r['evaluations'][str(r['a_waves'])])
    return dict(owner=before,rows=rows,counts=counts,correct=sum(counts.values()),ticks=sum(v['ticks']for v in rows.values()),restored=True)

def cell(ex,r,base,donor,base_f,donor_f):
    core=ex.core;br=ex.bridge;base.restore();owner=core.spiking_language_loop;_require_native_owner_storage(core)
    w=weight(donor.snapshot);require(w.shape==owner.w_projector.shape and w.dtype==owner.w_projector.dtype,'cross weight layout')
    require(tuple(owner.token_ids)==tuple(range(50257)),'cross vocabulary')
    require(owner.w_projector.data_ptr()!=weight(base.snapshot).data_ptr() and owner.w_projector.data_ptr()!=w.data_ptr(),'live W aliases immutable checkpoint')
    try:
        # Exact diagonal doesn't write; crossed cell writes one tensor only.
        if donor is not base:
            with torch.no_grad():owner.w_projector.copy_(w)
        whole,other,version=_runtime_digests(core,paths={'w':PATH},owners={'w':owner.w_projector})
        expected=expected_hybrid(base.snapshot,donor.snapshot)
        require(whole==expected and other==base_f['other_sha']and data_sha256(owner.w_projector)==donor_f['w_sha'],'hybrid not exactly one tensor')
        s=state(core,br);require(s['owner_sha']==whole and s['sidecar_sha']==base.side and s['bank_sha']==base.bank and s['trace_sha']==base.trace and _source(br)==base.source,'hybrid source-side state changed')
        result=read(ex,r);require(result['owner']==s,'hybrid evaluated a different owner')
        result.update(hybrid=dict(expected_full_sha=expected,actual_full_sha=whole,other_sha=other,w_sha=donor_f['w_sha'],runtime_version=version,sidecar_sha=s['sidecar_sha'],bank_sha=s['bank_sha'],trace_sha=s['trace_sha']))
    finally:
        restored=base.restore();require(restored==checkpoint_receipt(base),'hybrid base restore mismatch')
    result['base_restored']=restored
    return result

def run_factorial(ex,r,reference,prior,waves=1):
    core=ex.core;br=ex.bridge;A=tuple(r['A']);B=tuple(r['B'])
    root=BridgeCheckpoint(core,br);initial=checkpoint_receipt(root);r['B_fork_root']=initial
    require(waves==1 and reference['status']=='complete' and reference['root_restored']and reference['B_gate']=='matched_fork_complete' and prior['status']=='complete'and prior['root_restored']and prior['B_gate']=='transaction_complete','reference incomplete')
    keys=('seed','shape','root_sha','source_pins','A','AH','B','BH','lessons','evaluations','A_gate')
    require(all(equal(r[k],reference[k])and equal(r[k],prior[k])for k in keys),'actual A receipts differ')
    require(initial==reference['B_fork_root']==prior['B_fork_root']and waves==reference['B_waves']==prior['B_waves'],'actual B root mismatch')
    p=prior['B_arms']['transaction_waterfill'];require(p['root']==initial,'prior root')
    r['reference_exact']=True;r['prior_transaction_exact']=True;r['B_waves']=1;r['gate_sources']=A;r['B_witness_sources']=A[:2]
    arm=dict(root=root.restore(),lessons=[],cells={},evaluations={});r['B_arms']['causal_factorial']=arm;ex.save()
    old_final=r['evaluations'][str(r['a_waves'])];limited=ex.evaluate(A[:2],features_for=A[:2],max_tokens=2)
    fields=('output','finish','correct','ticks','rows','preparation','reads','mesh','transport')
    parity=all(all(old_final[s][k]==limited[s][k]for k in fields)for s in A[:2]);old_max=2 if parity else 4
    require(old_max==reference['B_witness_budget']['max_tokens']==prior['B_witness_budget']['max_tokens'],'reference witness budget')
    r['B_witness_budget']=dict(max_tokens=old_max,exact_initial_parity=parity,initial_parity_ticks=sum(v['ticks']for v in limited.values()))
    try:
        l0,b0,a0=teach(ex,r,B[0],0,old_max);p0=p['lessons'][0]
        require(equal(l0,{k:v for k,v in p0.items()if k!='transaction'})and equal(b0,p0['transaction']['before'])and equal(a0,p0['transaction']['candidate']),'first actual B lesson differs')
        g0=read(ex,r);require(g0['correct']==4 and equal(g0['rows'],p0['transaction']['gate']),'first accepted A differs')
        arm['lessons'].append(dict(label='north_full',lesson=l0,before=b0,after=a0,gate=g0));ex.save()
        before=BridgeCheckpoint(core,br);f0=factors(core,br,before);arm['before_factor']=f0;ex.save()
        l1,b1,a1=teach(ex,r,B[1],1,old_max);p1=p['lessons'][1]
        require(equal(l1,{k:v for k,v in p1.items()if k!='transaction'})and equal(b1,p1['transaction']['before'])and equal(a1,p1['transaction']['candidate']),'conflict full-dose differs')
        after=BridgeCheckpoint(core,br);f1=factors(core,br,after);arm['after_factor']=f1;arm['full_state_delta']=delta_inventory(before.snapshot,after.snapshot)
        require(f0['w_sha']!=f1['w_sha']and f0['other_sha']!=f1['other_sha'],'degenerate causal factors')
        arm['lessons'].append(dict(label='east_full',lesson=l1,before=b1,after=a1));ex.save()
        for name,base,donor,bf,df in (('C0W0',before,before,f0,f0),('C1W1',after,after,f1,f1),('C0W1',before,after,f0,f1),('C1W0',after,before,f1,f0)):
            z=cell(ex,r,base,donor,bf,df)
            if name=='C0W0':require(equal(z['rows'],p0['transaction']['gate']),'before diagonal differs')
            if name=='C1W1':require(equal(z['rows'],p1['transaction']['gate']),'after diagonal differs')
            arm['cells'][name]=z;ex.save();print('factorial',name,z['correct'],flush=True)
        before.restore();lz,bz,az=teach(ex,r,B[1],1,old_max,dose=0.)
        require(equal(bz,b1)and all(lz['mesh'][0][k]==l1['mesh'][0][k]for k in ('feature_sha','scores_sha','input_sha','frame_ticks','eventful','position')),'zero actual first onset differs')
        live=core.spiking_language_loop.w_projector;zsha=data_sha256(live)
        require(zsha==f0['w_sha']and all(c['local'] is None or(c['local']['applied_norm']==0. and c['local']['certificate']['dose']==0.)for c in lz['credit']),'zero trial modified actual W')
        zero_full,zero_other,zero_version=_runtime_digests(core,paths={'w':PATH},owners={'w':live});require(zero_full==az['owner_sha']and zero_other!=f0['other_sha'],'zero whole remaining-state digest')
        versions={};zs=core.export_runtime_state(reuse_tensors=True,versions=versions);require(data_sha256(zs)==zero_full,'zero inventory owner mismatch');arm['zero_state_delta']=delta_inventory(before.snapshot,zs);require(all(t._version==v for t,v in versions.values())and data_sha256(zs)==zero_full,'zero inventory changed while read');del zs
        gz=read(ex,r);require(gz['owner']==az,'zero read wrong owner')
        arm['zero']=dict(lesson=lz,before=bz,after=az,w_sha=zsha,other_sha=zero_other,runtime_version=zero_version,gate=gz,restored=before.restore());ex.save()
        arm['outcome']={**{name:z['correct']for name,z in arm['cells'].items()},'zero':gz['correct']}
    finally:
        r['B_fork_restored']=root.restore();ex.save()
    r['B_gate']='causal_factorial_complete';ex.save()
