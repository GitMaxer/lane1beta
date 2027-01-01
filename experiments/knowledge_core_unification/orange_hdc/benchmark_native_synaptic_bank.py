import json,sys,time
from pathlib import Path
import numpy as np
import torch
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from local_margin_credit import CreditPolicy
from native_synaptic_bank import ExactSynapticBank,BankPermit
from native_flat_scope import t_sha
from test_wave35_historical_dendritic_credit import step,sha

def fixture(seed):
    torch.manual_seed(seed);m=SparselyGatedCorticalMoE(2,32,8)
    for c in m.columns:
        c.pyr.cfg.stochastic=False;c.branch_credit_bool_enabled=True;c.pyr.cfg.c_m=.1;c.w_ff.w_slow.fill_(2.);c.w_ff.mask.fill_(True);c.w_ff.enable_block_sparse=False
    l=SpikingLanguageLoop(m,seed=seed+1,projector_optimizer='sgd',projector_weight_decay=0.)
    l.ensure_tokens(list(range(50257)));l.representation_updates_enabled=False;l.mesh_synapse_updates_enabled=False
    return m,l

def observation(m,tid,x):
    for c in m.columns:c.dendrite.plateau.fill_(4.)
    a=step(m,tid,x)
    for c in m.columns:c.dendrite.plateau.zero_()
    b=step(m,tid+1,x);b.zone_event_frames=tuple(a.zone_event_frames)+tuple(b.zone_event_frames)
    return b

def run(seed):
    m,l=fixture(seed);md,ld=fixture(seed);assert sha(m)==sha(md)and torch.equal(l.w_projector,ld.w_projector)
    base=l.w_projector;root=t_sha(base);dense_base=ld.w_projector.detach().clone();dense={}
    bank=ExactSynapticBank(l);g=torch.Generator().manual_seed(seed+2)
    permits={k:BankPermit(l,k,'obs-'+k,0,'a'*64,'b'*64,object())for k in('A','B')}
    p=CreditPolicy('waterfill',cap=256);q=CreditPolicy('waterfill',cap=256);records=[]
    for i,k in enumerate(('A','B','A','B','B','A')):
        x=torch.randn(8,generator=g)*.2+3.
        a=observation(m,2*i+1,x);d=observation(md,2*i+1,x)
        target=102 if k=='A'else 220
        t=time.perf_counter()
        ld.w_projector=dense.get(k,dense_base).detach().clone()
        scores=ld.predict(d,ld.token_ids)
        with q.scope(ld,50256):r=ld.learn(d,target,ld.token_ids)
        dense[k]=ld.w_projector.detach().clone();dense_s=time.perf_counter()-t
        t=time.perf_counter();permit=permits[k]
        with bank.scope(k,permit,lambda:permit,writing=True)as w:
            z=l.predict(a,l.token_ids)
            with p.scope(l,50256):v=l.learn(a,target,l.token_ids)
            assert torch.equal(z,scores)and r==v and p.receipts[-1]==q.receipts[-1]
            assert torch.equal(w,dense[k]) and sha(m)==sha(md)
        bank_s=time.perf_counter()-t
        assert l.w_projector is base and t_sha(base)==root
        meta=bank.receipts[-1];records.append(dict(key=k,actual_tick=2*i+2,updated=v['updated'],exact_scores=True,exact_credit=True,exact_W=True,base_exact=True,
                                                   actual_native_owner_sha=sha(m),payload_bytes=meta['payload_bytes'],columns=meta['columns'],dense_s=dense_s,bank_s=bank_s))
    total=sum(x[0].numel()*x[0].element_size()+x[1].numel()*x[1].element_size()for x in bank.banks.values())
    result=dict(seed=seed,records=records,full_bytes=base.numel()*base.element_size(),two_dense_bytes=2*base.numel()*base.element_size(),bank_payload_bytes=total,
                working_full_bytes=base.numel()*base.element_size(),base_sha=root,scope_commits=bank.commits)
    bank.close();return result
if __name__=='__main__':
    torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1])
    for seed in(10601,10603):
        out['rows'].append(run(seed));dest.write_text(json.dumps(out,indent=2)+'\n')
    out['status']='complete';dest.write_text(json.dumps(out,indent=2)+'\n')
