import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from transition_base_scores import compact,base_scores,tiled,private_scores
from native_flat_scope import t_sha
def stats(a,b):
    return dict(exact=bool(torch.equal(a.view(torch.int32),b.view(torch.int32))),different=int((a.view(torch.int32)!=b.view(torch.int32)).sum()),max_abs=float((a-b).abs().max()))
def run(archive,manifest,actual,assets):
    m=json.loads(manifest.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);ids=tuple(sorted(e.id_to_token));bundle,_=prepare(e,ids,archive,m['archive_sha'])
    try:base=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
    finally:bundle.close()
    original_sha=t_sha(base);v=compact(base);raw=actual.read_bytes();x=json.loads(raw);inputs=[]
    require=x['status']=='complete'and x['root_restored'];assert require
    for phase in ('B1','B3'):
     for sid,r in x['B_arms']['train_gate_zero']['evaluations'][phase].items():
        z=r['rows'][0];f=torch.tensor(z['feature'],dtype=torch.float32);assert t_sha(f)==z['feature_sha'];inputs.append((phase+':'+sid,f))
    g=torch.Generator().manual_seed(17901)
    for j in range(12):inputs.append((f'random-{j}',torch.randn(516,generator=g)*[1.,1e-8,8.][j%3]))
    zero=torch.zeros(516);negzero=zero.clone();negzero[128:384]=-0.;inputs.extend((('zero',zero),('signed_zero',negzero)))
    rows=[]
    for name,f in inputs:
        t=time.perf_counter();ref=f@base;native=time.perf_counter()-t;t=time.perf_counter();new=base_scores(f,v);fast=time.perf_counter()-t
        z=dict(source=name,native_s=native,compact_s=fast,**stats(ref,new))
        if not z['exact']:
            t=time.perf_counter();other=tiled(f,v,512);z['tiled512_s']=time.perf_counter()-t;z['tiled512']=stats(ref,other)
        rows.append(z)
    private=[]
    for n in(16,128,512,1024):
      for j,f in enumerate((inputs[j][1]for j in(0,12,24,36))):
        cols=torch.cat((torch.tensor([0,50256]),torch.randperm(50256,generator=g)[:n*2])).unique(sorted=True)[:n-1];cols=torch.cat((cols,torch.tensor([50256]))).unique(sorted=True);assert len(cols)==n
        values=base[:,cols]+torch.randn(516,n,generator=g)*.01
        t=time.perf_counter();full=base.clone();full[:,cols]=values;ref=f@full;native=time.perf_counter()-t
        t=time.perf_counter();new=private_scores(f,v,cols,values,16);fast=time.perf_counter()-t;private.append(dict(n=n,panel=j,dense_clone_score_s=native,compact_private_s=fast,**stats(ref,new)))
    assert t_sha(base)==original_sha
    return dict(status='complete',base_sha=original_sha,actual_feature_source_sha=hashlib.sha256(raw).hexdigest(),archive_sha=m['archive_sha'],base_bytes=base.numel()*base.element_size(),transition_bytes=v.numel()*v.element_size(),rows=rows,private=private,no_native_read=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5])),indent=2)+'\n')
