"""Reproduce actual shared-suffix baseline and independently bind raw decisions to native trace."""
import argparse,json
from pathlib import Path
import torch
from frequency_credit import run
from actual import probe
from probe import clock,sha,PIN
from ziwago.organism.trainer_handoff import runtime_source_sha256

def evaluate(a):
    o,c,base=run(a,a.seed,a.scaled,return_core=True);prior=json.loads((a.dir/f'frequency_{a.seed}_{"scaled" if a.scaled else "native"}.json').read_text())['result'];assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==prior
    rows=[]
    for i,x in enumerate(base['cases']):
        for hist in ((),('outside weather',),('unrelated note','ambient silence','quiet background')):
            q=probe(o,c,'emit ordered literal '+x['word'],x['alternative']+[c.eos_token_id],hist,False,max_tokens=5,verify_trace=True)
            ref=base['free'][len(rows)];assert {k:v for k,v in q.items() if k!='verified_completion'}==ref
            rows.append(q);print('trace',a.seed,a.scaled,i,q['verified_completion'],flush=True)
    return dict(seed=a.seed,scaled=a.scaled,baseline=base,queries=rows,training_ticks=base['training_ticks'],physical_ticks=base['physical_ticks']+sum(x['ticks'] for x in rows),sll=base['sll'],verified_owners=base['verified_owners'],public_calls=base['public_calls']+len(rows),teacher_calls=base['teacher_calls'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--scaled',action='store_true');a=p.parse_args();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    r=evaluate(a);(a.dir/f'trace_{a.seed}_{"scaled" if a.scaled else "native"}.json').write_text(json.dumps(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),result=r),ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
