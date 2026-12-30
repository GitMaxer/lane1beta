import json,sys,time,hashlib
from pathlib import Path
import torch
from fast_compact_tdr import E
from cold_projector_only import prepare
from native_flat_scope import require,t_sha
from native_credit_ledger import make,encode,decode,write_new,recover,digest
def source(archive,manifest,assets):
 m=json.loads(manifest.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);b,_=prepare(e,tuple(sorted(e.id_to_token)),archive,m['archive_sha'])
 try:W=(b.columns/b.columns.norm(dim=0,keepdim=True).clamp_min(1e-12)).contiguous()
 finally:b.close()
 return W,m
def run(out,archive,manifest,actual,assets,dest):
 W,m=source(archive,manifest,assets);raw=actual.read_bytes();x=json.loads(raw)
 t=time.perf_counter();l=make(x,digest(raw),m['archive_sha'],t_sha(W));data=encode(l);enc=time.perf_counter()-t
 write_new(dest,data);h=digest(data);t=time.perf_counter();loaded=decode(dest.read_bytes(),h);dec=time.perf_counter()-t
 require(loaded==l,'exact canonical archived local-credit ledger')
 t=time.perf_counter();A,B1,B3,stats=recover(W,loaded);rec=time.perf_counter()-t
 p=dict(status='complete',source_sha=digest(raw),archive_sha=h,native_source_archive_sha=m['archive_sha'],native_report_bytes=len(raw),ledger_bytes=len(data),A_sha=t_sha(A),B1_sha=t_sha(B1),B3_sha=t_sha(B3),initial_sha=t_sha(W),encode_s=enc,decode_s=dec,recover_s=rec,ledger_stats=stats,no_physical_replay=True,no_native_return=True)
 out.write_text(json.dumps(p,indent=2)+'\n')
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
