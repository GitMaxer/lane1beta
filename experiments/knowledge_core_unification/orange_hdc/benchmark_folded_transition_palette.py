import sys,json,time,hashlib
from pathlib import Path
import numpy as np
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from folded_transition_palette import Palette
from native_flat_scope import t_sha
def run(archive,manifest,actual,assets):
    m=json.loads(manifest.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);ids=tuple(sorted(e.id_to_token));b,_=prepare(e,ids,archive,m['archive_sha'])
    try:
        index=b.window.index._sdr_bits;n=len(index);rows=np.repeat(np.arange(n,dtype=np.int32),np.diff(index.offset));cols=(index.data%256).astype(np.int32);counts=np.zeros((n,256),dtype=np.uint8);np.add.at(counts,(rows,cols),1)
        full=(b.columns/b.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous();v=full[128:384].contiguous()
    finally:b.close()
    t=time.perf_counter();p=Palette.build(counts,v);build=time.perf_counter()-t;t=time.perf_counter();z=p.decode(0,n);decode=time.perf_counter()-t;assert torch.equal(v.view(torch.int32),z.view(torch.int32));del z
    x=json.loads(actual.read_text());inputs=[(s,torch.tensor(r['rows'][0]['feature'],dtype=torch.float32))for s,r in x['B_arms']['train_gate_zero']['evaluations']['B3'].items()];g=torch.Generator().manual_seed(18101);inputs+=[('random',torch.randn(516,generator=g)),('zero',torch.zeros(516)),('small',torch.randn(516,generator=g)*1e-8)]
    rows=[]
    for name,f in inputs:
        t=time.perf_counter();ref=f@full;native=time.perf_counter()-t;t=time.perf_counter();c=f[128:384]@v;current=time.perf_counter()-t;assert torch.equal(ref.view(torch.int32),c.view(torch.int32))
        a=dict(source=name,native_s=native,transition_s=current,tiles={})
        for width in(256,1024,4096):
            t=time.perf_counter();y=p.scores(f,width);sec=time.perf_counter()-t;a['tiles'][str(width)]=dict(seconds=sec,exact=bool(torch.equal(ref.view(torch.int32),y.view(torch.int32))),different=int((ref.view(torch.int32)!=y.view(torch.int32)).sum()),max_abs=float((ref-y).abs().max()))
        rows.append(a)
    return dict(status='complete',seed=m['seed'],archive_sha=m['archive_sha'],actual_feature_source_sha=hashlib.sha256(actual.read_bytes()).hexdigest(),transition_sha=p.transition_sha,full_bytes=full.numel()*full.element_size(),transition_bytes=v.numel()*v.element_size(),palette_bytes=p.nbytes,palettes=len(p.palette),sparse_bins=len(p.pos),build_s=build,decode_s=decode,rows=rows,no_native_read=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5])),indent=2)+'\n')
