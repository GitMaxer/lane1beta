"""DCC/ACL actual local readout update factorial, tiny CPU owner only.

Native dendritic plateau and local supervised readout calls; not physical
Mesh SLL learning. No source/learning-law change, G3, GPU or trainer.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

import torch

from ziwago.cortex.dcc import DevelopmentalReadinessController
from ziwago.cortex.tiled_glia import TiledGlialControl
from ziwago.cognition.language.parts.regulators import ReadoutRegulators
from ziwago.organism.trainer_handoff import data_sha256


ARMS={'00':(False,False),'10':(True,False),'01':(False,True),'11':(True,True)}
STEPS=12


def _norm(x):
    return float(x.detach().double().norm())


def _plateau(core,query,prefix):
    r=core.dendritic_plateau_readout
    q=core.compute_stimulus_vec64(query)
    return _plateau_vector(r,q,[core.get_vec64(t) for t in prefix])


def _plateau_vector(r,q,prefix):
    lag,h,s=r.basal_prefix_state(q,prefix)
    d=r.compute_dendritic_plateau_state(*lag,len(prefix),q,h_prev=h,s_emitted=s)
    return dict(q=q.detach().clone(),d=d.detach().clone(),lag=lag,h=h,s=s,pos=len(prefix))


def _probe(core,record,old,new):
    before=data_sha256(core.export_runtime_state())
    r=core.dendritic_plateau_readout
    with core.evaluation_context():
        raw=r.logit_scale*r.predict_next_token_logits(
            *record['lag'],record['pos'],record['q'],h_prev=record['h'],s_emitted=record['s'])
        components={k:r.logit_scale*x for k,x in r._readout_components(
            record['d'],record['q'],len(r.col_to_tok)).items()}
        torch.testing.assert_close(raw,sum(components.values()),rtol=2e-6,atol=2e-6)
        pair=raw[r.tok_to_col[old]]-raw[r.tok_to_col[new]]
        result=dict(raw=raw.detach().clone(),old_margin=float(pair),new_margin=-float(pair),
                    old_rank=1+int((raw>raw[r.tok_to_col[old]]).sum()+
                        (raw[:r.tok_to_col[old]]==raw[r.tok_to_col[old]]).sum()),
                    new_rank=1+int((raw>raw[r.tok_to_col[new]]).sum()+
                        (raw[:r.tok_to_col[new]]==raw[r.tok_to_col[new]]).sum()),
                    raw_argmax=r.col_to_tok[int(raw.argmax())],
                    components={k:x.detach().clone() for k,x in components.items()})
    assert data_sha256(core.export_runtime_state())==before
    return result


def _weight_receipt(r):
    return data_sha256((r.w_dend_out,r.w_core_dend_out,r.w_swr_dend_out,
                        r.shield.u_slow,r.bank_router.export_state_dict()
                        if callable(getattr(r.bank_router,'export_state_dict',None))
                        else None))


def _controller_receipt(r):
    return data_sha256((r._dcc.export_state_dict() if r._dcc is not None else None,
                        r._acl.export_state_dict() if r._acl is not None else None))


def _fixture():
    from test_v19_spiking_language import tiny_core
    core=tiny_core()
    r=core.dendritic_plateau_readout
    for t in range(8):
        r._ensure_token_col(t)
    # Isolate DCC/ACL axes, keep the genuine Fusi shield and independent sparse
    # bank learning live equally across all arms. Not production defaults.
    r.fisher_anchor_enabled=False;r.mca_enabled=False
    r.dcc_enabled=False;r.acl_enabled=False
    old=_plateau(core,[3,4],[5,6])
    independent=_plateau(core,[8,9],[10,11])
    # Genuine plateau input and native protected-core write. The challenge
    # intentionally contradicts the shared old context, not a language task.
    r._learn_readout_token(old['d'],old['q'],r.tok_to_col[0],f_mod=2.)
    r._learn_readout_token(independent['d'],independent['q'],r.tok_to_col[1],f_mod=2.)
    quiet=_plateau_vector(r,old['q'],[torch.zeros(r.d_vec)])
    assert quiet['d'].count_nonzero()==0
    assert old['d'].count_nonzero()>0 and independent['d'].count_nonzero()>0
    return core,old,independent,quiet


def _observe_update(r,record,target,f_mod):
    """Call actual native learner; observe the true admitted row-gain seam.

    Independent local weight oracle uses received error/scale/gain and prior
    shield, not a replacement learner or synthetic row event.
    """
    reg=type(r._regulators); original=reg.apply_local_update
    witness=[];w_before=r.w_dend_out.detach().clone()
    core_before=r.w_core_dend_out.detach().clone()
    def observer(owner,readout,w,d_nmda,error,scale,protect=False,row_gain=None):
        assert readout is r and w is r.w_dend_out and not protect
        rows=d_nmda.nonzero().flatten()
        n=error.numel()
        g=torch.ones(rows.numel(),dtype=d_nmda.dtype) if row_gain is None else row_gain.detach().clone()
        slow=owner.shield.u_slow.index_select(0,rows).detach().clone()
        initial=w.detach().clone()
        proposed=d_nmda[rows,None]*error[None,:]*float(scale)
        expected=initial.detach().clone()
        expected[rows,:n]+=proposed*g[:,None]/(1.+owner.shield.kappa_shield*slow[:,None])
        original(owner,readout,w,d_nmda,error,scale,protect=protect,row_gain=row_gain)
        torch.testing.assert_close(w,expected,atol=2e-6,rtol=2e-6)
        witness.append(dict(rows=rows.tolist(),gain=g.tolist(),error=error.detach().tolist(),
                           scale=float(scale),oracle_error=_norm(w-expected)))
    with patch.object(reg,'apply_local_update',observer):
        stats=r._learn_readout_token(record['d'],record['q'],r.tok_to_col[target],f_mod=f_mod)
    assert torch.equal(r.w_core_dend_out,core_before)  # challenge is non-protected
    delta=r.w_dend_out-w_before
    if witness:
        assert len(witness)==1
        z=witness[0]
        rows=torch.tensor(z['rows'])
        ts=r.acl_tile_size
        expected=torch.ones(rows.numel())
        if r.acl_enabled:
            expected*=r._acl.gate_from_calcium(r._acl.C)[rows//ts]
        if r.dcc_enabled:
            expected*=r._dcc.effective_plasticity()[rows//ts]
        torch.testing.assert_close(torch.tensor(z['gain']),expected,rtol=0,atol=0)
        z['weight_delta_l2']=_norm(delta)
        z['changed_rows']=int(delta.count_nonzero(dim=1).count_nonzero())
        z['changed_row_ids']=delta.count_nonzero(dim=1).nonzero().flatten().tolist()
    else:
        assert not bool(delta.count_nonzero())
    return dict(stats=stats,receipt=witness[0] if witness else None,weight_delta=delta)


def _small_state(r):
    return dict(dcc=(dict(age=r._dcc.age.tolist(),eta=r._dcc.eta.tolist(),
                    readiness=r._dcc.readiness.tolist(),closed=r._dcc.closed.tolist(),
                    effective=r._dcc.effective_plasticity().tolist(),
                    consecutive=r._dcc.consecutive_ready.tolist()) if r._dcc is not None else None),
        acl=(dict(age=r._acl.age.tolist(),calcium=r._acl.C.tolist(),exposure=r._acl.G.tolist(),
                  labels=r._acl.state.tolist(),gate=r._acl.gate_from_calcium(r._acl.C).tolist())
                  if r._acl is not None else None))


def _no_credit(r,quiet,active):
    results=[]
    for name,record,f_mod in [('no_plateau',quiet,1.),('no_modulation',active,0.)]:
        weights=_weight_receipt(r);ctl=_controller_receipt(r)
        report=_observe_update(r,record,2,f_mod)
        assert _weight_receipt(r)==weights and _controller_receipt(r)==ctl
        assert report['receipt'] is None and report['stats']['readout_token_updates']==0
        results.append(dict(kind=name,active_rows=int(record['d'].count_nonzero()),f_mod=f_mod,
                            weights_exact=True,controllers_exact=True))
    return results


def _arm(core,anchor,old,independent,quiet,*,dcc,acl):
    sha=data_sha256(anchor)
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==sha
    r=core.dendritic_plateau_readout
    r.dcc_enabled=dcc;r.acl_enabled=acl
    initial=r.w_dend_out.detach().clone()
    protected_core=r.w_core_dend_out.clone()
    tick=core.chemistry.tick
    try:
        # All arms consume identical genuine d_NMDA and target, but subsequent
        # errors can legitimately differ as local/bank weights change.
        receipts=[]
        no_credit_pre=_no_credit(r,quiet,old)
        first=None
        for i in range(STEPS):
            result=_observe_update(r,old,2,1.)
            if first is None:
                first=result['weight_delta'].clone()
            receipts.append(dict(step=i+1,stats=result['stats'],receipt=result['receipt'],
                                 controllers=_small_state(r)))
        no_credit_post=_no_credit(r,quiet,old)
        before_probe=data_sha256(core.export_runtime_state())
        after_old=_probe(core,old,0,2)
        after_independent=_probe(core,independent,1,2)
        assert data_sha256(core.export_runtime_state())==before_probe
        assert tick==core.chemistry.tick and torch.equal(protected_core,r.w_core_dend_out)
        return dict(first=first,total=r.w_dend_out-initial,steps=receipts,
                    no_credit_pre=no_credit_pre,no_credit_post=no_credit_post,
                    old=after_old,independent=after_independent,
                    end_sha=before_probe,physical_ticks=0)
    finally:
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==sha


def _retention_stress(core,anchor,old,quiet):
    """Actual captured eligible observations, explicit accelerated config.

    Direct module true/false retention replay is separate from actual native
    wrapper, which passes retention_ok=True implicitly. No learning-law edit.
    """
    sha=data_sha256(anchor)
    core.load_runtime_state(anchor,remove_missing_attributes=True)
    assert data_sha256(core.export_runtime_state())==sha
    r=core.dendritic_plateau_readout
    r.acl_enabled=True;r.dcc_enabled=True
    # Deliberately low thresholds make a short *boundary* control, not a
    # proposal to weaken defaults. Both use the native controller laws.
    r._dcc=DevelopmentalReadinessController(4,theta_r=.005,window_w=2,
                                            itpc_threshold=.001,min_plastic_fraction=.25)
    r._acl=TiledGlialControl(4,tile_size=16,theta1=.00001,theta2=.00002,
                             readiness_threshold=.001,min_plastic_fraction=.25)
    real_dcc=DevelopmentalReadinessController.tick; real_acl=TiledGlialControl.step
    receipts=[]
    def dcc_observer(owner,obs,dt,retention_ok=True):
        before=owner.export_state_dict()
        actual=real_dcc(owner,obs,dt,retention_ok=retention_ok)
        control=DevelopmentalReadinessController(4)
        control.load_state_dict(before)
        blocked=real_dcc(control,obs,dt,retention_ok=False)
        assert torch.equal(actual,blocked)
        receipts.append(dict(kind='DCC',actual_retention=retention_ok,
            actual_obs={k:v.tolist() for k,v in obs.items()},
            actual_closed=owner.closed.tolist(),blocked_closed=control.closed.tolist(),
            actual_eta=owner.effective_plasticity().tolist(),
            blocked_eta=control.effective_plasticity().tolist()))
        return actual
    def acl_observer(owner,spikes,dt,awake=True,iota=0.,readiness=None,retention_ok=True):
        before=owner.export_state_dict()
        actual=real_acl(owner,spikes,dt,awake=awake,iota=iota,readiness=readiness,retention_ok=retention_ok)
        control=TiledGlialControl(4,tile_size=16)
        control.load_state_dict(before)
        blocked=real_acl(control,spikes,dt,awake=awake,iota=iota,readiness=readiness,retention_ok=False)
        assert torch.equal(actual,blocked)
        receipts.append(dict(kind='ACL',actual_retention=retention_ok,
            actual_labels=owner.state.tolist(),blocked_labels=control.state.tolist(),
            actual_gate=actual.tolist(),blocked_gate=blocked.tolist(),
            identical_gate_despite_retention=True))
        return actual
    rows=[]
    try:
        with patch.object(DevelopmentalReadinessController,'tick',dcc_observer),patch.object(TiledGlialControl,'step',acl_observer):
            for i in range(3):
                receipts.clear()
                result=_observe_update(r,old,2,1.)
                rows.append(dict(step=i+1,actual=result['receipt'],controllers=_small_state(r),
                                 direct_retention_controls=list(receipts)))
        no_credit=_no_credit(r,quiet,old)
        old_probe=_probe(core,old,0,2)
        return dict(steps=rows,no_credit=no_credit,protected_probe=_json_probe(old_probe),
                    explicit_accelerated_config=True)
    finally:
        core.load_runtime_state(anchor,remove_missing_attributes=True)
        assert data_sha256(core.export_runtime_state())==sha


def _contrast(v):
    a,b,c,d=(v[k].double() for k in ('00','10','01','11'))
    m=(d-c)-(b-a)
    return dict(norms={k:_norm(x) for k,x in v.items()},interaction_l2=_norm(m),
                dcc_without_acl_l2=_norm(b-a),dcc_with_acl_l2=_norm(d-c),
                acl_without_dcc_l2=_norm(c-a),acl_with_dcc_l2=_norm(d-b))


def _json_probe(r):
    return {**r,'raw':r['raw'].tolist(),'components':{k:x.tolist() for k,x in r['components'].items()}}


def _theoretical(ts):
    n=min(ts,32)
    exc=math.sqrt(n)/ts # nonnegative unit-L2 plateau
    itpc=exc/(exc+.5)
    gated=itpc*min(1.,n/20.)
    # Smooth gate is bounded by the max calcium reaction target if initial C
    # is zero, iota zero, and actual diffusion remains a convex step.
    calcium=.05*exc
    acl_max=1/(1+math.exp(-(4*(calcium-.2)/.15-1)))
    # E/I upper bound includes the actual finite epsilon.
    balance=min((exc+1e-6)/(.5+1e-6),1.)
    ei=balance*min(1.,exc+.5)
    return dict(tile_size=ts,max_exc=exc,max_itpc=itpc,max_gated_itpc=gated,
                max_readiness=.4*gated+.4+.2*ei,max_acl_gate_from_zero=acl_max)


def study():
    core,old,independent,quiet=_fixture()
    anchor=core.export_runtime_state();sha=data_sha256(anchor)
    initial_old=_probe(core,old,0,2)
    initial_independent=_probe(core,independent,1,2)
    assert data_sha256(core.export_runtime_state())==sha
    arms={k:_arm(core,anchor,old,independent,quiet,dcc=dcc,acl=acl)
          for k,(dcc,acl) in ARMS.items()}
    contrast={field:_contrast({k:v[field] for k,v in arms.items()}) for field in ('first','total')}
    first_receipts={k:v['steps'][0]['receipt'] for k,v in arms.items()}
    row_ids=torch.tensor(first_receipts['00']['rows'])
    assert all(v['rows']==first_receipts['00']['rows'] and v['error']==first_receipts['00']['error']
               and v['scale']==first_receipts['00']['scale'] for v in first_receipts.values())
    g10=torch.tensor(first_receipts['10']['gain']);g01=torch.tensor(first_receipts['01']['gain'])
    g11=torch.tensor(first_receipts['11']['gain'])
    assert torch.equal(g11,g10*g01)
    predicted=arms['00']['first'].clone()
    predicted[row_ids]*=g11[:,None]
    product_error=_norm(arms['11']['first']-predicted)
    assert product_error<2e-6
    stress=_retention_stress(core,anchor,old,quiet)
    assert sha==data_sha256(core.export_runtime_state())
    return dict(anchor_sha=sha,restored_sha=data_sha256(core.export_runtime_state()),
                local_update_calls=STEPS*len(arms)+len(stress['steps']),physical_ticks=0,
                initial_old=_json_probe(initial_old),initial_independent=_json_probe(initial_independent),
                plateau=dict(l2=_norm(old['d']),active_rows=int(old['d'].count_nonzero()),
                            tile_counts=old['d'].view(4,16).count_nonzero(1).tolist(),
                            tile_means=old['d'].view(4,16).mean(1).tolist(),
                            quiet_active_rows=int(quiet['d'].count_nonzero())),
                theoretical_default=_theoretical(16),theoretical_gated_itpc_max_at_tile20=_theoretical(20),
                factorial=contrast,first_product_oracle=dict(row_gain_exact=True,
                    materialized_weight_product_error=product_error),
                arms={k:{**{j:x for j,x in v.items() if j not in ('first','total','old','independent')},
                         'first_l2':_norm(v['first']),'total_l2':_norm(v['total']),
                         'old':_json_probe(v['old']),'independent':_json_probe(v['independent'])}
                      for k,v in arms.items()},
                retention_stress=stress,release_permitted=False,
                learning_law_changed=False,trainer_or_core_changed=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    result=study()
    Path(args.output).write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
