"""Existing native event-recovery option on same trained trajectory checkpoint."""
import argparse,json
from pathlib import Path
import torch
from sequence import run,free_sequence,FIXTURE,HIST
from probe import clock,sha,PIN
def evaluate(a):
    seed=184;arm='span_trust';o,c,base=run(a,seed,arm,return_core=True);rows=[]
    for i,(prompt,target) in enumerate(FIXTURE[seed]):
        for hist in HIST:
            g=[free_sequence(o,c,prompt,target,hist,extra_windows=n) for n in (0,1,2,4)]
            for r in g:r.update(i=i,seed=seed)
            rows.extend(g);print('recovery',i,hist,[(x['extra_windows'],x['decision'],x['finish'],x['ticks']) for x in g],flush=True)
    return dict(seed=seed,arm=arm,control=base,queries=rows,training_ticks=base['training_ticks'],physical_ticks=base['physical_ticks']+sum(x['ticks'] for x in rows),sll=base['sll'],verified_owners=base['verified_owners'],
                public_calls=base['public_calls']+len(rows),teacher_calls=base['teacher_calls'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--waves',type=int,default=12);a=p.parse_args()
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a);(a.dir/'recovery.json').write_text(json.dumps(dict(source=PIN,result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
