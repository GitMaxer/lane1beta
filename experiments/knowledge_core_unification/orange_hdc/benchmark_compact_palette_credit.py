import json,sys,time
from pathlib import Path
from fast_compact_tdr import E
from compact_palette_credit import recover_pair
from native_flat_scope import require
def run(palette,pm,credit,cm,assets):
 m=json.loads(pm.read_text());l=json.loads(cm.read_text());e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed'])
 kw=dict(parent_source_sha=m['parent_source_archive_sha'],actual_source_sha=l['source_sha'],initial_W_sha=l['initial_sha'],phase_pins=(l['A_sha'],l['B1_sha'],l['B3_sha']))
 p,s,z=recover_pair(e,palette,m['archive_sha'],credit,l['archive_sha'],**kw)
 require(p.full_W_sha==m['full_W_sha'] and p.transition_sha==m['transition_sha'],'exact actual compact source palette')
 neg=[]
 for key in ('parent_source_sha','actual_source_sha','initial_W_sha'):
    bad={**kw,key:'0'*64}
    try:recover_pair(e,palette,m['archive_sha'],credit,l['archive_sha'],**bad)
    except (ValueError,RuntimeError):neg.append(key)
    else:raise AssertionError('foreign pair admitted')
 return dict(status='complete',source_seed=m['seed'],palette_pin=m['archive_sha'],ledger_pin=l['archive_sha'],palette_bytes=palette.stat().st_size,ledger_bytes=credit.stat().st_size,combined_bytes=palette.stat().st_size+credit.stat().st_size,negative_refused=neg,**z,no_full_W_allocation_in_replay=True,no_native_return=True)
if __name__=='__main__':Path(sys.argv[1]).write_text(json.dumps(run(*map(Path,sys.argv[2:])),indent=2)+'\n')
