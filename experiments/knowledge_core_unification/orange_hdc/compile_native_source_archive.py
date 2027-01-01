"""Independent actual native encoder source archive, not actual owner or learned W."""
import json,sys,time,hashlib
from pathlib import Path
from fast_compact_tdr import E,FastTDRWindow,fast_pin
from tdr_compile_archive import save
def run(seed,assets,archive):
    t=time.perf_counter();e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=seed);constructor=time.perf_counter()-t
    ids=tuple(sorted(e.id_to_token));assert len(ids)==50257
    t=time.perf_counter();w=FastTDRWindow(e,ids);compile_s=time.perf_counter()-t
    try:
        source=fast_pin(e);t=time.perf_counter();expected,n=save(w,e,archive);export_s=time.perf_counter()-t
    finally:w.close()
    return dict(status='complete',seed=seed,source_sha=source,archive_sha=expected,archive_bytes=n,constructor_s=constructor,compile_s=compile_s,export_s=export_s,token_count=len(ids),assets={p:hashlib.sha256((assets/p).read_bytes()).hexdigest()for p in ('vocab.json','merges.txt')},no_owner=True)
if __name__=='__main__':Path(sys.argv[4]).write_text(json.dumps(run(int(sys.argv[1]),Path(sys.argv[2]),Path(sys.argv[3])),indent=2)+'\n')
