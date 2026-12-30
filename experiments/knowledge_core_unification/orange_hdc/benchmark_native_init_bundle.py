import os,sys,json,time
from pathlib import Path
import torch
from fast_compact_tdr import E
from native_init_bundle import NativeInitBundle
from ziwago.cognition.language.tdr import TokenCandidateIndex
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256

def run(seed,assets):
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);ids=tuple(range(e.vocab_size));m=SparselyGatedCorticalMoE(n_columns=4,neurons_per_column=128,seed=seed);a=CoincidenceLanguageLoop(m,seed=seed);z=CoincidenceLanguageLoop(m,seed=seed)
 for l in(a,z):l.set_token_code_provider(e.encode_token_id)
 t=time.perf_counter();ref=TokenCandidateIndex(e);ref.ensure_vocab(ids);tdr_s=time.perf_counter()-t;t=time.perf_counter();a.ensure_tokens(ids);old=time.perf_counter()-t;t=time.perf_counter();b=NativeInitBundle(e,ids);bundle=time.perf_counter()-t
 try:
  t=time.perf_counter();assert b.apply(z,e,ids)==len(ids);apply=time.perf_counter()-t;assert torch.equal(a.w_projector,z.w_projector)and a.token_ids==z.token_ids and a.token_to_col==z.token_to_col and a.token_vsa_initialized_count==z.token_vsa_initialized_count and torch.equal(a.generator.get_state(),z.generator.get_state());wsha=data_sha256(a.w_projector)
  assert all(torch.equal(torch.as_tensor(b.window.index._sdr_bits[i].astype('int64')),torch.tensor(x))for i,x in enumerate(ref._sdr_bits))and torch.equal(b.window.index._vsa,ref._vsa)
  # Full-vocab outputs, exact same TDR candidate report in actual source.
  qs=[]
  for i in(1,17,2048,40000):
   q=e.project_token_to_cortex(i);kw=dict(budget=64,reserved_tokens=[0],pool_c_scores={i:.8},capture_pool_provenance=True);oldp=ref.propose(q,[i,17],ids,**kw);new,_,_=b.window.query(e,((q,[i,17],kw),));assert new[0]==oldp;qs.append(i)
  return dict(seed=seed,n=len(ids),stock_tdr_s=tdr_s,stock_native_ensure_s=old,stock_combined_s=tdr_s+old,direct_bundle_s=bundle,direct_apply_s=apply,direct_combined_s=bundle+apply,direct_tdr_compile_s=b.window.build_s,fold_s=b.fold_s,exact_projector=True,W_sha=wsha,exact_token_map=True,exact_generator=True,exact_tdr_proposals=len(qs),source_sha=b.window.source,projector_bytes=a.w_projector.numel()*a.w_projector.element_size())
 finally:b.close()
if __name__=='__main__':
 assets=Path(os.environ['ORANGE_BPE_ASSETS']);o=Path(sys.argv[1]);r=[]
 for seed in(9301,9303):
  r.append(run(seed,assets));print(seed,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
