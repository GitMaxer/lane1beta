import os,sys,json,time,tempfile
from pathlib import Path
import torch
from fast_compact_tdr import FastTDRWindow,E
from tdr_compile_archive import save,load
from compact_projector_init import folded_columns
from ziwago.organism.trainer_handoff import data_sha256

def run(seed,assets):
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);ids=tuple(range(e.vocab_size));t=time.perf_counter();w=FastTDRWindow(e,ids);build=time.perf_counter()-t
 try:
  with tempfile.TemporaryDirectory(prefix='orange-tdr-archive-')as d:
   p=Path(d)/'tdr.bin';t=time.perf_counter();sha,size=save(w,e,p);export=time.perf_counter()-t;e2=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);t=time.perf_counter();z=load(p,e2,sha);recover=time.perf_counter()-t;assert z.packed==w.packed and z.source==w.source and torch.equal(z.index._vsa,w.index._vsa)
   qs=tuple((e.project_token_to_cortex(i),[i,17],{'budget':64,'reserved_tokens':[0],'pool_c_scores':{i:.7}})for i in(17,100,2048,12340,40000,50256));assert w.query(e,qs)[0]==z.query(e2,qs)[0];t=time.perf_counter();x=folded_columns(w,e,batched=True);y=folded_columns(z,e2,batched=True);assert torch.equal(x,y);wsha=data_sha256(x);fold_s=time.perf_counter()-t;z.close();return dict(seed=seed,n=len(ids),archive_bytes=size,archive_pin=sha,source_sha=w.source,packed_sha=w.packed,cold_source_compile_s=build,archive_export_s=export,archive_load_s=recover,exact_all_packed_and_vectors=True,actual_proposals=len(qs),exact_initial_columns=len(ids),initial_W_sha=wsha,fold_both_s=fold_s)
 finally:w.close()
if __name__=='__main__':
 assets=Path(os.environ['ORANGE_BPE_ASSETS']);o=Path(sys.argv[1]);r=[]
 for seed in(9331,9333):
  r.append(run(seed,assets));print(seed,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
