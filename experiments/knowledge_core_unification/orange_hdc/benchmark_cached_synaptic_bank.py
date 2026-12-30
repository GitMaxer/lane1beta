import json,sys,time
from pathlib import Path
import numpy as np
import torch
from benchmark_native_synaptic_bank import fixture,observation
from native_synaptic_bank import ExactSynapticBank,BankPermit
from cached_native_synaptic_bank import CachedExactSynapticBank
from local_margin_credit import CreditPolicy
from native_flat_scope import t_sha
from test_wave35_historical_dendritic_credit import sha

def run(seed):
    m,l=fixture(seed);md,ld=fixture(seed);assert sha(m)==sha(md)and torch.equal(l.w_projector,ld.w_projector)
    base=l.w_projector;bd=ld.w_projector;root=t_sha(base);ref=ExactSynapticBank(l);fast=CachedExactSynapticBank(ld)
    p=CreditPolicy('waterfill',cap=256);q=CreditPolicy('waterfill',cap=256)
    permits=[{k:BankPermit(owner,k,'obs-'+k,0,'a'*64,'b'*64,object())for k in('A','B')}for owner in(l,ld)]
    g=torch.Generator().manual_seed(seed+2);recs=[]
    for i,k in enumerate(('A','B','A','B','B','A')):
        x=torch.randn(8,generator=g)*.2+3.;a=observation(m,2*i+1,x);d=observation(md,2*i+1,x);target=102 if k=='A'else 220
        # Alternate measured order to reduce load drift.
        results=[None,None];times=[None,None]
        for j in([0,1]if i%2==0 else[1,0]):
            owner,bank,policy,out=(l,ref,p,a)if j==0 else(ld,fast,q,d)
            permit=permits[j][k];t=time.perf_counter()
            with bank.scope(k,permit,lambda:permit,writing=True)as w:
                s=owner.predict(out,owner.token_ids)
                with policy.scope(owner,50256):r=owner.learn(out,target,owner.token_ids)
                results[j]=(t_sha(s),r,policy.receipts[-1],t_sha(w))
            times[j]=time.perf_counter()-t
        assert results[0]==results[1]and sha(m)==sha(md)and l.w_projector is base and ld.w_projector is bd and t_sha(base)==t_sha(bd)==root
        assert ref.banks[k][2]==fast.banks[k][2]
        recs.append(dict(key=k,updated=results[0][1]['updated'],exact_scores_credit_W=True,reference_s=times[0],cached_s=times[1],columns=len(ref.banks[k][0])))
    reads=[]
    for i,k in enumerate(('A','A','B','B','B','A','A','B')):
        z=[];times=[None,None];pins=[None,None]
        for j in([0,1]if i%2==0 else[1,0]):
            bank=ref if j==0 else fast;permit=permits[j][k];t=time.perf_counter()
            with bank.scope(k,permit,lambda:permit)as w:pins[j]=t_sha(w)
            times[j]=time.perf_counter()-t
        assert pins[0]==pins[1]
        reads.append(dict(key=k,exact_W=True,reference_s=times[0],cached_s=times[1]))
    report=dict(seed=seed,records=recs,reads=reads,base_exact=True,reuse=fast.reuse_count,switch=fast.switch_count,retained_work_bytes=bd.numel()*bd.element_size())
    ref.close();fast.close();return report
if __name__=='__main__':
    torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1])
    for s in(11201,11203):
        out['rows'].append(run(s));dest.write_text(json.dumps(out,indent=2)+'\n')
    out['status']='complete';dest.write_text(json.dumps(out,indent=2)+'\n')
