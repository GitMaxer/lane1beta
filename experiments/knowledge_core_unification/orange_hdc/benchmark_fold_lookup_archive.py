import os,json,time,sys,tempfile
from pathlib import Path
import torch
from fast_compact_tdr import E,FastTDRWindow
from compact_projector_init import folded_columns
from fast_fold_lookup import lookup_fold
from tdr_compile_archive import save,load
from materialized_native_tdr import materialize
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree
def run(seed,assets):
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);ids=tuple(sorted(e.id_to_token));assert len(ids)==50257
 t=time.perf_counter();w=FastTDRWindow(e,ids);compile_s=time.perf_counter()-t
 t=time.perf_counter();ref=folded_columns(w,e,516,False);scalar_s=time.perf_counter()-t
 t=time.perf_counter();fast,n=lookup_fold(w,e);lookup_s=time.perf_counter()-t
 same=data_sha256(ref)==data_sha256(fast);bad=int((ref.view(torch.int32)!=fast.view(torch.int32)).sum())
 # Preserve negative evidence separately rather than use approximate W.
 with tempfile.TemporaryDirectory()as d:
  p=Path(d)/'compiled.tdr';t=time.perf_counter();pin,nb=save(w,e,p);save_s=time.perf_counter()-t
  e2=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed)
  t=time.perf_counter();v=load(p,e2,pin);load_s=time.perf_counter()-t
  t=time.perf_counter();cold,n2=lookup_fold(v,e2);cold_s=time.perf_counter()-t
  assert n==n2 and data_sha256(cold)==data_sha256(fast)
  t=time.perf_counter();a=materialize(w,e);build_ref=time.perf_counter()-t
  t=time.perf_counter();b=materialize(v,e2);build_cold=time.perf_counter()-t
  assert data_sha256(export_runtime_tree({'cache':a}))==data_sha256(export_runtime_tree({'cache':b}))
  full_equal=False
  if same:
   ww=ref/ref.norm(dim=0,keepdim=True).clamp_min(1e-12);zz=cold/cold.norm(dim=0,keepdim=True).clamp_min(1e-12);full_equal=data_sha256(ww)==data_sha256(zz);assert full_equal
  v.close()
 w.close();return dict(seed=seed,actual_columns=len(ids),unique_integer_norms=n,exact_scalar_fold=same,bit_mismatches=bad,exact_normalized_W=full_equal,exact_native_cache=True,compile_s=compile_s,scalar_fold_s=scalar_s,lookup_fold_s=lookup_s,archive_bytes=nb,archive_sha=pin,archive_save_s=save_s,archive_load_s=load_s,cold_lookup_s=cold_s,materialize_ref_s=build_ref,materialize_cold_s=build_cold)
if __name__=='__main__':
 torch.set_num_threads(1);out={'status':'in_progress','rows':[]};dest=Path(sys.argv[1]);assets=Path(sys.argv[2])
 for seed in(14501,14503):
  out['rows'].append(run(seed,assets));dest.write_text(json.dumps(out,indent=2))
 out['status']='complete';dest.write_text(json.dumps(out,indent=2))
