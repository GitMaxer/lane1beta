import sys,json,time
from pathlib import Path
import torch
from benchmark_native_synaptic_bank import fixture,observation
from benchmark_sparse_bank_scores import bitstats,tiled
from packed_bank_scores import packed_scores
from native_flat_scope import t_sha
from native_synaptic_bank import ExactSynapticBank,BankPermit
from local_margin_credit import CreditPolicy

def compare(read,base,cols,values,expected):
    out={}
    for width in (16,32,64):
        t=time.perf_counter();z=packed_scores(read,base,cols,values,width);elapsed=time.perf_counter()-t
        out[str(width)]=dict(seconds=elapsed,**bitstats(z,expected,cols))
    return out
def run(seed):
    m,l=fixture(seed);base=l.w_projector;root=t_sha(base);bank=ExactSynapticBank(l)
    g=torch.Generator().manual_seed(seed+2);permits={k:BankPermit(l,k,'obs-'+k,0,'a'*64,'b'*64,object())for k in('A','B')}
    p=CreditPolicy('waterfill',cap=256);records=[];last_read=None
    for i,k in enumerate(('A','B','A','B','B','A','A','B')):
        x=torch.randn(8,generator=g)*.2+3.;a=observation(m,2*i+1,x);target=102 if k=='A'else 220
        rec=bank.banks.get(k)
        cols=torch.empty(0,dtype=torch.int64)if rec is None else rec[0];values=torch.empty((516,0),dtype=torch.float32)if rec is None else rec[1];permit=permits[k]
        with bank.scope(k,permit,lambda:permit,writing=True)as w:
            expected=l.predict(a,l.token_ids);read=l.decoder_input(l.last_features).to(w)
            assert t_sha(read@w)==t_sha(expected)
            row=dict(key=k,tick=2*i+2,feature_sha=t_sha(read),native_score_sha=t_sha(expected),columns=len(cols),eventful=bool(l.last_spike_nonzero),methods=compare(read,base,cols,values,expected))
            if l.last_spike_nonzero:last_read=read.clone()
            with p.scope(l,50256):r=l.learn(a,target,l.token_ids)
            row['learn_updated']=r['updated'];records.append(row)
        assert l.w_projector is base and t_sha(base)==root
    stress=[]
    edge=torch.tensor([0,1,15,16,31,32,63,64,50239,50240,50255,50256])
    for n in (16,128,512):
        cols=torch.cat((edge,torch.randperm(50257,generator=g)[:n*2])).unique(sorted=True)
        other=cols[~torch.isin(cols,edge)][:n-len(edge)];cols=torch.cat((edge,other)).sort().values
        for feat,scale in ((last_read,1.),(last_read,1024.),(torch.randn(516,generator=g)*1e-3,1.),(torch.zeros(516),1.)):
            vals=torch.randn((516,len(cols)),generator=g)*scale
            t=time.perf_counter();w=base.detach().clone();w[:,cols]=vals;expected=feat@w;dense=time.perf_counter()-t
            stress.append(dict(columns=len(cols),scale=scale,feature_sha=t_sha(feat),dense_materialize_score_s=dense,methods=compare(feat,base,cols,vals,expected)))
    assert t_sha(base)==root;bank.close();return dict(seed=seed,records=records,stress=stress,base_sha=root)
if __name__=='__main__':
    torch.set_num_threads(1);out={'status':'in_progress','torch':torch.__version__,'threads':torch.get_num_threads(),'rows':[]};dest=Path(sys.argv[1])
    for seed in (12501,12503):
        out['rows'].append(run(seed));dest.write_text(json.dumps(out,indent=2))
    out['status']='complete';dest.write_text(json.dumps(out,indent=2))
