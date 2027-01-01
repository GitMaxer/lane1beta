import sys,json,time
from pathlib import Path
import torch
from benchmark_native_synaptic_bank import fixture,observation
from native_flat_scope import t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from local_margin_credit import CreditPolicy
from ziwago.cortex.spiking_language import without_prediction_credit,_PREDICTIONS
from ziwago.organism.trainer_handoff import data_sha256
from test_wave35_historical_dendritic_credit import sha
from guarded_packed_bank_read import read
def dyn(loop):return data_sha256(loop.export_dynamic_state_dict())
def full(loop):return data_sha256(loop.export_state_dict(reuse_tensors=True))
def run(seed):
    m,l=fixture(seed);md,ld=fixture(seed);assert sha(m)==sha(md)and full(l)==full(ld)
    banks=[ExactSynapticBank(l),ExactSynapticBank(ld)];owners=[l,ld];ps=[CreditPolicy('waterfill',cap=256),CreditPolicy('waterfill',cap=256)]
    permits=[{k:BankPermit(owner,k,'obs-'+k,0,'a'*64,'b'*64,object())for k in('A','B','C')}for owner in owners];g=torch.Generator().manual_seed(seed+2)
    for i,k in enumerate(('A','B','A','B','B','A')):
        x=torch.randn(8,generator=g)*.2+3.;a=observation(m,2*i+1,x);d=observation(md,2*i+1,x);target=102 if k=='A'else 220;res=[]
        for j,o in enumerate((a,d)):
            p=permits[j][k]
            with banks[j].scope(k,p,lambda:p,writing=True)as w:
                s=owners[j].predict(o,owners[j].token_ids)
                with ps[j].scope(owners[j],50256):r=owners[j].learn(o,target,owners[j].token_ids)
                res.append((t_sha(s),r,ps[j].receipts[-1],t_sha(w)))
        assert res[0]==res[1] and sha(m)==sha(md)and full(l)==full(ld)
    rows=[]
    for i,k in enumerate(('A','B','C','A','A','B','B','A')):
        x=torch.randn(8,generator=g)*.2+3.;a=observation(m,13+2*i,x);d=observation(md,13+2*i,x)
        times=[None,None];scores=[None,None]
        for j in([0,1]if i%2==0 else[1,0]):
            p=permits[j][k];start=time.perf_counter()
            if j==0:
                with banks[j].scope(k,p,lambda:p)as w:
                    with without_prediction_credit(l):scores[j]=l.predict(a,l.token_ids)
            else:scores[j]=read(banks[j],k,p,lambda:p,d)
            times[j]=time.perf_counter()-start
        assert t_sha(scores[0])==t_sha(scores[1])and full(l)==full(ld)and sha(m)==sha(md)and l not in _PREDICTIONS and ld not in _PREDICTIONS
        assert all(b.banks[k2][2]==banks[0].banks[k2][2]for b in banks for k2 in b.banks)
        rows.append(dict(key=k,eventful=bool(l.last_spike_nonzero),columns=0 if k not in banks[0].banks else len(banks[0].banks[k][0]),strict_s=times[0],packed_s=times[1],exact_full_score=True,exact_full_SLL=True,exact_physical=True))
    b=banks[1];p=permits[1]['A'];before=full(ld);physical=sha(md)
    def guard(fn):
        try:fn()
        except (RuntimeError,ValueError):pass
        else:raise AssertionError('required refusal')
        assert full(ld)==before and sha(md)==physical and ld not in _PREDICTIONS and not b.active
    guard(lambda:read(b,'A',p,lambda:None,d))
    guard(lambda:read(b,'A',permits[0]['A'],lambda:permits[0]['A'],d))
    counter=[0]
    def revoke():
        counter[0]+=1
        return p if counter[0]<3 else None
    guard(lambda:read(b,'A',p,revoke,d))
    rec=b.banks['A'];v=rec[1].clone();v[0,0]+=1;b.banks['A']=(rec[0],v,rec[2])
    guard(lambda:read(b,'A',p,lambda:p,d));b.banks['A']=rec
    b.close();banks[0].close();return dict(seed=seed,rows=rows,refusals=4,base_exact=True)
if __name__=='__main__':
    torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1])
    for seed in(12601,12603):
        out['rows'].append(run(seed));dest.write_text(json.dumps(out,indent=2))
    out['status']='complete';dest.write_text(json.dumps(out,indent=2))
