"""Actual initial transition source + observed features, synthetic layered writes."""
import hashlib,json,sys,time,statistics
from pathlib import Path
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from transition_base_scores import compact,private_scores
from native_flat_scope import t_sha
from layered_projector import Layer,Private,score,merge
from immutable_layered_projector import prepare as imm_prepare,score as imm_score
def run(archive,manifest,actual,assets):
    m=json.loads(manifest.read_text())
    e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed'])
    bundle,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
    try: base=(bundle.columns/bundle.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
    finally: bundle.close()
    v=compact(base); b=t_sha(v); root=t_sha(base); raw=actual.read_bytes(); a=json.loads(raw)
    assert a['status']=='complete' and a['root_restored']
    fs=[]
    for phase in ('B1','B3'):
        for sid,r in a['B_arms']['train_gate_zero']['evaluations'][phase].items():
            z=r['rows'][0];f=torch.tensor(z['feature'],dtype=torch.float32);assert t_sha(f)==z['feature_sha'];fs.append((phase+':'+sid,f))
    g=torch.Generator().manual_seed(18601);rows=[]
    for ns,np in ((64,16),(256,81),(1024,256),(2048,1024)):
        s=torch.cat([torch.tensor([0,50256]),torch.randperm(50255,generator=g)[:ns-2]+1]).sort().values
        p=torch.cat([s[:np//2],s[-1:],torch.randperm(50255,generator=g)[:np*3]+1]).unique(sorted=True)
        p0=torch.cat([s[:np//2],s[-1:]]).unique(sorted=True)
        available=p[~torch.isin(p,s)][:np-len(p0)]
        p=torch.cat([p0,available]).sort().values;assert len(p)==np
        sv=(base[:,s]+torch.randn(516,ns,generator=g)*.01).contiguous()
        pv=(base[:,p]+torch.randn(516,np,generator=g)*.01).contiguous()
        pv[:,0]=base[:,p[0]];pv[0,-1]=-0.
        sh=Layer.build(b,7,s,sv);owner=object();digest=hashlib.sha256(b'synthetic-source-186').hexdigest()
        pr=Private.build(owner,'src',digest,sh,p,pv);uc,uv=merge(s,sv,p,pv)
        t=time.perf_counter();prepared=imm_prepare(v,sh,pr,owner,'src',digest);prep=time.perf_counter()-t;receipt=(owner,'src',digest,sh.generation,sh.sha)
        assert len(uc)==ns+np-len(torch.tensor([q for q in p.tolist() if q in set(s.tolist())]))
        for sid,f in fs:
            t=time.perf_counter();full=base.clone();full[:,s]=sv;full[:,p]=pv;ref=f@full;dense=time.perf_counter()-t
            t=time.perf_counter();fast=private_scores(f,v,uc,uv);pure=time.perf_counter()-t
            t=time.perf_counter();protect,meta=score(f,v,sh,pr,owner,'src',digest,lambda:owner);guard=time.perf_counter()-t
            t=time.perf_counter();hot=imm_score(prepared,f,lambda:receipt);prepared_s=time.perf_counter()-t
            same=lambda x:bool(torch.equal(x.view(torch.int32),ref.view(torch.int32)))
            rows.append(dict(source=sid,shared=ns,private=np,dense_s=dense,packed_s=pure,guard_s=guard,packed_exact=same(fast),guard_exact=same(protect),prepared_exact=same(hot),prepared_s=prepared_s,prepare_s=prep,prepared_bytes=prepared.logical_bytes,**meta))
        for changed in [Layer.build(b,8,s,sv),Layer.build(b,7,s,sv+1)]:
            try:score(fs[0][1],v,changed,pr,owner,'src',digest,lambda:owner)
            except (ValueError,RuntimeError):pass
            else:raise AssertionError('stale private accepted')
    assert root==t_sha(base) and b==t_sha(v)
    return dict(status='complete',source_sha=root,compact_sha=b,feature_source_sha=hashlib.sha256(raw).hexdigest(),base_bytes=base.numel()*4,compact_bytes=v.numel()*4,rows=rows,synthetic_overlay=True,no_native_authority=True)
if __name__=='__main__': Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
