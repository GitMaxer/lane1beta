"""One independent process per exact learned-projector cold reconstruction."""
import argparse,hashlib,json,resource,time,platform
from pathlib import Path
import torch
from fast_compact_tdr import E
from transition_palette_archive import load as dense_palette
from compact_palette_credit import load_compact
from native_credit_ledger import load as credit_load,recover as dense_recover
from sparse_credit_ledger import recover as sparse_recover,full_digest
from compact_phase_archive import load as phase_load
from credit_suffix_archive import load as suffix_load
from native_flat_scope import require,t_sha
def run(mode,work,root,assets):
    m=json.loads((root/'HDC182_SOURCE_8921.json').read_text());l=json.loads((root/'HDC193_RESULTS.json').read_text());p9=json.loads((root/'HDC209_RESULTS.json').read_text());p11=json.loads((root/'HDC211_RESULTS.json').read_text());pins=(l['A_sha'],l['B1_sha'],l['B3_sha'])
    t=time.perf_counter();e=E(str(assets/'vocab.json'),str(assets/'merges.txt'),n_base=2048,n_sdr=2048,n_modules=8,active_per_module=5,d_out=64,seed=m['seed']);construct=time.perf_counter()-t
    t=time.perf_counter();palette=work/'orange-hdc182-source8921.palette'
    if mode=='dense':p=dense_palette(palette,e,m['archive_sha']);require(p.full_W_sha==l['initial_sha'],'exact source W')
    else:p=load_compact(palette,e,m['archive_sha']);require(p.full_W_sha==l['initial_sha'],'exact source compact W')
    load_s=time.perf_counter()-t;t=time.perf_counter()
    if mode=='dense':
      led=credit_load(work/'orange-hdc193-source8921.credit',l['archive_sha']);A,B1,B3,stats=dense_recover(p.w,led);got=tuple(t_sha(w)for w in(A,B1,B3));history='full';b=l['ledger_bytes']
    elif mode=='compact':
      led=credit_load(work/'orange-hdc193-source8921.credit',l['archive_sha']);sn,stats=sparse_recover(p.base,led);got=tuple(full_digest(p.base,c,v)for c,v in sn);history='full';b=l['ledger_bytes']
    elif mode=='snapshots':
      q=next(x for x in p9['snapshots']if x['incremental']);sn=phase_load(p.base,work/'orange-hdc209-source8921-chain.phase',q['archive_sha'],l['source_sha'],l['archive_sha'],l['initial_sha'],pins);got=tuple(full_digest(p.base,c,v)for c,v in sn);history='phase_only';b=q['archive_bytes']
    elif mode=='hybrid':
      A=phase_load(p.base,work/'orange-hdc211-source8921-A.phase',p11['A_checkpoint_sha'],l['source_sha'],l['archive_sha'],l['initial_sha'],(pins[0],))[0]
      ss=suffix_load(work/'orange-hdc211-source8921-B.credit',p11['B_suffix_sha'],full_sha=l['archive_sha'],source_sha=l['source_sha'],initial_sha=l['initial_sha'],A_sha=pins[0],B1_sha=pins[1],B3_sha=pins[2]);sn,stats=sparse_recover(p.base,ss,initial_snapshot=A,start_phase=1);got=tuple(full_digest(p.base,c,v)for c,v in [A]+sn);history='B_suffix';b=p11['hybrid_bytes']
    else:raise ValueError('fixed profile')
    require(got==pins,'all three exact original full W')
    recover_s=time.perf_counter()-t
    return dict(mode=mode,history=history,palette_bytes=m['archive_bytes'],additional_archive_bytes=b,source_construct_s=construct,palette_load_s=load_s,recover_s=recover_s,total_s=construct+load_s+recover_s,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,platform=platform.system(),torch=torch.__version__,threads=torch.get_num_threads(),phase_pins=list(got),exact=True,no_whole_organism=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--mode',choices=('dense','compact','snapshots','hybrid'),required=True);a.add_argument('--work',type=Path,required=True);a.add_argument('--root',type=Path,required=True);a.add_argument('--assets',type=Path,required=True);p=a.parse_args();torch.set_num_threads(1);print(json.dumps(run(p.mode,p.work,p.root,p.assets)))
