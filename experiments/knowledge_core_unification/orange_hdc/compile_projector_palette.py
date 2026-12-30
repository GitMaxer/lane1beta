"""Convert exact independent source compile archive to cold palette; no learned W."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from fast_compact_tdr import E,fast_pin
from cold_projector_only import prepare
from folded_transition_palette import Palette
from transition_palette_archive import save,load,apply
from native_flat_scope import t_sha
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
def make(assets,seed):return E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=seed)
def run(source,manifest,target,assets):
    m=json.loads(manifest.read_text());e=make(assets,m['seed']);ids=tuple(sorted(e.id_to_token));b,_=prepare(e,ids,source,m['archive_sha'])
    try:
        index=b.window.index._sdr_bits;n=len(index);rows=np.repeat(np.arange(n,dtype=np.int32),np.diff(index.offset));cols=(index.data%256).astype(np.int32);counts=np.zeros((n,256),dtype=np.uint8);np.add.at(counts,(rows,cols),1)
        full=(b.columns/b.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
    finally:b.close()
    h=t_sha(full);t=time.perf_counter();p=Palette.build(counts,full[128:384].contiguous());build=time.perf_counter()-t;t=time.perf_counter();expected,nb=save(p,e,ids,h,target);export=time.perf_counter()-t
    receiver=make(assets,m['seed']);t=time.perf_counter();loaded=load(target,receiver,expected);load_s=time.perf_counter()-t;assert torch.equal(full.view(torch.int32),loaded.w.view(torch.int32))
    m0=SparselyGatedCorticalMoE(n_columns=4,neurons_per_column=128,seed=m['seed']);loop=CoincidenceLanguageLoop(m0,seed=m['seed']+19);loop.set_token_code_provider(receiver.encode_token_id)
    t=time.perf_counter();assert apply(loop,receiver,loaded,expected)==len(ids);apply_s=time.perf_counter()-t;assert t_sha(loop.w_projector)==h
    return dict(status='complete',seed=m['seed'],source_sha=fast_pin(receiver),archive_sha=expected,archive_bytes=nb,parent_source_archive_sha=m['archive_sha'],full_W_sha=h,transition_sha=p.transition_sha,logical_sparse_palette_bytes=p.nbytes,palettes=len(p.palette),build_s=build,export_s=export,load_verify_expand_s=load_s,actual_isolated_receiver_apply_s=apply_s,token_count=len(ids),exact_full_W=True,no_full_flat=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(Path(sys.argv[2]),Path(sys.argv[3]),Path(sys.argv[4]),Path(sys.argv[5])),indent=2)+'\n')
