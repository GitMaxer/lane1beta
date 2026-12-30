from pathlib import Path
import json,sys,time
import torch
from fast_compact_tdr import E
from compact_palette_credit import recover_pair
from compact_phase_archive import encode,load
from native_credit_ledger import digest,write_new
from native_flat_scope import require
def run(palette,pm,credit,cm,assets,outdir):
 m=json.loads(pm.read_text());l=json.loads(cm.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed'])
 kw=dict(parent_source_sha=m['parent_source_archive_sha'],actual_source_sha=l['source_sha'],initial_W_sha=l['initial_sha'],phase_pins=(l['A_sha'],l['B1_sha'],l['B3_sha']))
 p,s,z=recover_pair(e,palette,m['archive_sha'],credit,l['archive_sha'],**kw);rows=[]
 for inc in(False,True):
    t=time.perf_counter();data,frames=encode(p.base,s,l['source_sha'],l['archive_sha'],p.full_W_sha,kw['phase_pins'],inc);enc=time.perf_counter()-t;h=digest(data);path=outdir/('orange-hdc209-source8921-chain.phase'if inc else'orange-hdc209-source8921-separate.phase')
    write_new(path,data);t=time.perf_counter();got=load(p.base,path,h,l['source_sha'],l['archive_sha'],p.full_W_sha,kw['phase_pins']);dec=time.perf_counter()-t
    require(all(torch.equal(c,k)and torch.equal(v.view(torch.int32),w.view(torch.int32))for (c,v),(k,w)in zip(s,got)),'bit-exact actual source phase sparse overlay snapshots')
    p.check(e,m['archive_sha']);rows.append(dict(incremental=inc,archive_sha=h,archive_bytes=len(data),encode_s=enc,decode_s=dec,frames=frames,exact=True))
 return dict(status='complete',source_sha=l['source_sha'],parent_ledger_sha=l['archive_sha'],palette_bytes=palette.stat().st_size,ledger_bytes=credit.stat().st_size,paired_credit_replay_s=z['replay_s'],paired_palette_load_s=z['palette_s'],snapshots=rows,no_native_return=True,not_equivalent_teacher_history=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
