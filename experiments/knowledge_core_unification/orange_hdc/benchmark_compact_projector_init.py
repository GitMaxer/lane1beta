import os,sys,time,json
from pathlib import Path
import torch
from fast_compact_tdr import FastTDRWindow,E,fast_pin
from compact_projector_init import folded_columns
from ziwago.cognition.language.role_vsa import token_code_to_projector_column
from ziwago.organism.trainer_handoff import data_sha256

def run(seed,assets):
 e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),seed=seed);ids=tuple(range(e.vocab_size));pin=fast_pin(e);t=time.perf_counter();a=torch.stack([token_code_to_projector_column(e.encode_token_id(i),516)for i in ids],dim=1);old=time.perf_counter()-t;assert fast_pin(e)==pin;w=FastTDRWindow(e,ids)
 try:
  t=time.perf_counter();b=folded_columns(w,e);new=time.perf_counter()-t;assert torch.equal(a,b);sha=data_sha256(a);an=a/a.norm(dim=0,keepdim=True);bn=b/b.norm(dim=0,keepdim=True);assert torch.equal(an,bn);normsha=data_sha256(an);del an,bn,b;t=time.perf_counter();c=folded_columns(w,e,batched=True);batch=time.perf_counter()-t;eq=(a==c).all(dim=0);worst=float((a-c).abs().max());return dict(seed=seed,n=len(ids),projector_bytes=a.numel()*a.element_size(),source_pin=pin,native_column_build_s=old,direct_shared_TDR_compile_s=w.build_s,folded_s=new,exact_column_count=len(ids),initial_sha=sha,normalized_sha=normsha,batch_s=batch,batch_exact_columns=int(eq.sum()),batch_max_diff=worst)
 finally:w.close()
if __name__=='__main__':
 assets=Path(os.environ['ORANGE_BPE_ASSETS']);o=Path(sys.argv[1]);r=[]
 for seed in(9271,9273):
  r.append(run(seed,assets));print(seed,flush=True);o.write_text(json.dumps(dict(status='in_progress',rows=r),indent=2)+'\n')
 o.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
