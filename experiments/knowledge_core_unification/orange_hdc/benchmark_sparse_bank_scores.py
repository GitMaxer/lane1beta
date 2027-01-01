import sys,json,time
from pathlib import Path
import torch
from benchmark_native_synaptic_bank import fixture,observation
from native_flat_scope import t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from local_margin_credit import CreditPolicy

def bitstats(z,expected,cols):
    bad=z.view(torch.int32)!=expected.view(torch.int32);n=int(bad.sum())
    return dict(exact=n==0,bad=n,bad_changed=int(bad[cols].sum()),max_abs=float((z-expected).abs().max()),winner_equal=int(z.argmax())==int(expected.argmax()),sha=t_sha(z))
def tiled(read,base,cols,values,width):
    result=read@base;tile=cols//width
    for t in tile.unique(sorted=True).tolist():
        a=t*width;b=min(a+width,base.shape[1]);w=base[:,a:b].contiguous().clone()
        sel=tile==t;ids=cols[sel];w[:,ids-a]=values[:,sel]
        result[ids]=(read@w)[ids-a]
    return result
def run(seed):
    m,l=fixture(seed);base=l.w_projector;root=t_sha(base);bank=ExactSynapticBank(l)
    g=torch.Generator().manual_seed(seed+2);permits={k:BankPermit(l,k,'obs-'+k,0,'a'*64,'b'*64,object())for k in('A','B')}
    p=CreditPolicy('waterfill',cap=256);records=[]
    for i,k in enumerate(('A','B','A','B','B','A','A','B')):
        x=torch.randn(8,generator=g)*.2+3.;a=observation(m,2*i+1,x);target=102 if k=='A'else 220
        rec=bank.banks.get(k)
        cols=torch.empty(0,dtype=torch.int64)if rec is None else rec[0];values=torch.empty((516,0),dtype=torch.float32)if rec is None else rec[1]
        permit=permits[k]
        with bank.scope(k,permit,lambda:permit,writing=True)as w:
            expected=l.predict(a,l.token_ids);read=l.decoder_input(l.last_features).to(w)
            assert t_sha(read@w)==t_sha(expected)
            row=dict(key=k,tick=2*i+2,feature_sha=t_sha(read),native_score_sha=t_sha(expected),columns=len(cols),eventful=bool(l.last_spike_nonzero),methods={})
            for method in ('direct','tile16','tile64','tile256'):
                start=time.perf_counter()
                if method=='direct':
                    result=read@base
                    if len(cols):result[cols]=read@values
                else:result=tiled(read,base,cols,values,int(method[4:]))
                elapsed=time.perf_counter()-start;row['methods'][method]=dict(seconds=elapsed,**bitstats(result,expected,cols))
            start=time.perf_counter();z=read@w;row['dense_s']=time.perf_counter()-start;assert t_sha(z)==t_sha(expected)
            with p.scope(l,50256):r=l.learn(a,target,l.token_ids)
            row['learn_updated']=r['updated'];records.append(row)
        assert l.w_projector is base and t_sha(base)==root
    bank.close();return dict(seed=seed,records=records,base_sha=root)
if __name__=='__main__':
    torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1])
    for seed in (12401,12403):
        out['rows'].append(run(seed));dest.write_text(json.dumps(out,indent=2))
    out['status']='complete';dest.write_text(json.dumps(out,indent=2))
