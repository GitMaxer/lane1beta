from pathlib import Path
import json,sys,time
import torch
from fast_compact_tdr import E
from compact_palette_credit import recover_pair
from compact_phase_archive import encode as phase_encode,decode as phase_decode,load as phase_load
from credit_suffix_archive import encode as suffix_encode,decode as suffix_decode
from native_credit_ledger import load as ledger_load,digest,write_new
from sparse_credit_ledger import recover
from native_flat_scope import require
def run(palette,pm,credit,cm,assets,outdir):
 m=json.loads(pm.read_text());l=json.loads(cm.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed'])
 kw=dict(parent_source_sha=m['parent_source_archive_sha'],actual_source_sha=l['source_sha'],initial_W_sha=l['initial_sha'],phase_pins=(l['A_sha'],l['B1_sha'],l['B3_sha']))
 p,s,z=recover_pair(e,palette,m['archive_sha'],credit,l['archive_sha'],**kw);full=ledger_load(credit,l['archive_sha'])
 t=time.perf_counter();a,_=phase_encode(p.base,s[:1],l['source_sha'],l['archive_sha'],p.full_W_sha,(l['A_sha'],),True);b=suffix_encode(full,l['archive_sha']);enc=time.perf_counter()-t
 aps=outdir/'orange-hdc211-source8921-A.phase';bps=outdir/'orange-hdc211-source8921-B.credit';write_new(aps,a);write_new(bps,b)
 t=time.perf_counter();A=phase_load(p.base,aps,digest(a),l['source_sha'],l['archive_sha'],p.full_W_sha,(l['A_sha'],))[0];checkpoint_s=time.perf_counter()-t
 t=time.perf_counter();suffix=suffix_decode(bps.read_bytes(),digest(b),full_sha=l['archive_sha'],source_sha=l['source_sha'],initial_sha=l['initial_sha'],A_sha=l['A_sha'],B1_sha=l['B1_sha'],B3_sha=l['B3_sha']);decode_s=time.perf_counter()-t
 t=time.perf_counter();got,stats=recover(p.base,suffix,initial_snapshot=A,start_phase=1);suffix_s=time.perf_counter()-t
 require(all(torch.equal(c,k)and torch.equal(v.view(torch.int32),w.view(torch.int32))for (c,v),(k,w)in zip(s,[A]+got)),'actual original full phase overlays exact')
 p.check(e,m['archive_sha'])
 return dict(status='complete',source_sha=l['source_sha'],original_ledger_sha=l['archive_sha'],A_checkpoint_sha=digest(a),B_suffix_sha=digest(b),A_checkpoint_bytes=len(a),B_suffix_bytes=len(b),hybrid_bytes=len(a)+len(b),original_ledger_bytes=credit.stat().st_size,palette_bytes=palette.stat().st_size,encode_s=enc,A_checkpoint_decode_s=checkpoint_s,B_suffix_decode_s=decode_s,B_suffix_replay_s=suffix_s,paired_full_replay_s=z['replay_s'],paired_palette_load_s=z['palette_s'],suffix_stats=stats,exact_phase_snapshots=True,no_native_return=True,not_equivalent_full_teacher_history=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
