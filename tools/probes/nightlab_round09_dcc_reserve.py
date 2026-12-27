"""Readout-local DCC open-count versus actual adaptation reserve (CPU).

Actual legacy dendritic plateau and local supervised update, synthetic small
inputs; *not* production Mesh language, no organism checkpoint or G3. No new
learning rule. Only explicit existing controls in off-policy test arms.
"""
from __future__ import annotations
import argparse, json, math
from pathlib import Path
import torch
import torch.nn.functional as F
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.cortex.moe_cortex import export_runtime_tree,load_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.dcc import DevelopmentalReadinessController


def owner_sha(r):return data_sha256(export_runtime_tree(r))
def configure(seed):
    r=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=8,seed=seed)
    for t in range(6):r._ensure_token_col(t)
    g=torch.Generator().manual_seed(seed+500)
    r.w_dend_out[:,:6].copy_(torch.randn(64,6,generator=g)*.01)
    # Isolate DCC's native multiplicative local row gate; independent bank
    # remains native and unmodified. Keep standard age tau/dt/tile geometry.
    r.fisher_anchor_enabled=False;r.mca_enabled=False;r.acl_enabled=False
    inputs=[]
    for i in range(4):
        q=F.normalize(torch.randn(64,generator=g),dim=0)
        prefixes=[F.normalize(torch.randn(64,generator=g),dim=0) for _ in range(i)]
        (v2,v1,v),h,s=r.basal_prefix_state(q,prefixes)
        d=r.compute_dendritic_plateau_state(v2,v1,v,i,q,h_prev=h,s_emitted=s)
        assert torch.isclose(d.norm(),torch.tensor(1.)) and bool((d>=0).all()) and d.count_nonzero()<=32
        inputs.append((d,q))
    return r,inputs


def update(r,d,q,target):
    prior=r.w_dend_out.clone();bank=data_sha256(export_runtime_tree(r.bank_router))
    # Compare actual full readout before learning; target is supplied in this
    # diagnostic supervision only, never entered into native free inference.
    c=r._readout_components(d,q,len(r.col_to_tok))
    logits=r.logit_scale*sum(c.values(),torch.zeros_like(next(iter(c.values()))))
    p=float(torch.softmax(logits,dim=0)[target])
    stats=r._learn_readout_token(d,q,target,1.)
    delta=(r.w_dend_out-prior).double()
    return dict(target=target,p_target_before=p,weight_delta_l2=float(delta.norm()),
        weight_delta_nnz=int(delta.count_nonzero()),bank_changed=bank!=data_sha256(export_runtime_tree(r.bank_router)),
        reported_token_updates=stats['readout_token_updates'],bank_token_updates=stats['bank_token_updates'],
        dcc_mean_gain=stats['dcc_mean_plasticity'],dcc_min_gain=stats['dcc_min_plasticity'])


def study(seed):
    r,inputs=configure(seed);initial=export_runtime_tree(r);anchor=owner_sha(r);observed=[];first_zero_eta=None
    sample={1,14,100,200,300,340,346,347,348,350,400,420}
    for i in range(1,421):
        d,q=inputs[(i-1)%4];target=i%6
        a=update(r,d,q,target); c=r._dcc
        if bool((c.eta==0).all()) and first_zero_eta is None:first_zero_eta=i
        if i in sample or i==first_zero_eta:
            a.update(step=i,age=c.age.tolist(),maturity=c.maturity.tolist(),
                available_tiles=int((~c.closed).sum()),positive_eta_tiles=int((c.effective_plasticity()>0).sum()),
                effective_eta_sum=float(c.effective_plasticity().sum()),readiness=c.readiness.tolist(),
                fp64_eta_reference=4*(-math.expm1(-float(c.age[0])/float(c.tau_mature[0])))*math.exp(-float(c.age[0])/float(c.tau_mature[0])))
            observed.append(a)
    assert first_zero_eta is not None
    assert int((~r._dcc.closed).sum())==4 and not bool(r._dcc.effective_plasticity().any())
    old=export_runtime_tree(r);old_sha=owner_sha(r);arms={}
    d,q=inputs[0];target=2
    for name in ('ordinary','reopen_all','dcc_off_control'):
        load_runtime_tree(r,old,_remove_missing_attributes=True)
        assert owner_sha(r)==old_sha
        if name=='reopen_all':
            assert r._dcc.reopen([0,1,2,3],reason='offline diagnostic')==4
        elif name=='dcc_off_control':r.dcc_enabled=False
        a=update(r,d,q,target); a.update(age=r._dcc.age.tolist(),
            available_tiles=int((~r._dcc.closed).sum()),effective_eta_sum=float(r._dcc.effective_plasticity().sum()))
        arms[name]=a
    load_runtime_tree(r,initial,_remove_missing_attributes=True)
    assert owner_sha(r)==anchor
    return dict(seed=seed,anchor=anchor,restored=owner_sha(r),aged_sha=old_sha,first_zero_eta_step=first_zero_eta,
                n_supervised_local_updates=420,samples=observed,arms=arms,
                input_active_rows=[int(d.count_nonzero()) for d,_ in inputs],
                release_permitted=False)


def explicit_reopen():
    # Separate actual DCC owner with admitted controlled ready observations
    # (not native default plateau proxies). Force no state assignments.
    c=DevelopmentalReadinessController(4,window_w=1,min_plastic_fraction=.25)
    obs=dict(itpc=torch.ones(4),pred_accuracy=torch.ones(4),exc=torch.ones(4),inh=torch.ones(4),n_events=torch.full((4,),20.))
    c.tick(obs,dt=1000.);c.tick(obs,dt=20000.)
    before=dict(age=c.age.tolist(),closed=c.closed.tolist(),eta=c.effective_plasticity().tolist())
    assert int(c.closed.sum())==3
    c.reopen([0,1,2,3],reason='controlled distribution shift')
    after=dict(age=c.age.tolist(),closed=c.closed.tolist(),eta=c.effective_plasticity().tolist())
    assert before['age']==after['age'] and before['eta']==after['eta']==[0.]*4
    return dict(before=before,after=after)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True);a=p.parse_args();torch.set_num_threads(1)
    report=dict(mode='OFFLINE_LEGACY_DCC_EFFECTIVE_RESERVE',studies=[study(19),study(73)],explicit_controller_reopen=explicit_reopen(),
                actual_physical_ticks=0,production_mesh_claim=False,release_permitted=False)
    Path(a.output).write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':main()
