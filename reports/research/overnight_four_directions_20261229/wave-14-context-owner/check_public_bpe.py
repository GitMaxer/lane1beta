"""Recompute native public ingress BPE on observed simple source strings."""
import argparse,json
from pathlib import Path
from context_live import setup,exact
from probe import clock,sha
def run(a):
    o,c,h,hf=setup(a,174)
    rows=[]
    for seed in (168,169):
        d=json.loads((a.dir/f'event_{seed}.json').read_text())['result']
        events=[e for w in d['owners'] for e in w['history']]+[e for q in d['queries'] for e in q['obs']]
        for e in events:
            ids=c.encode_text(e['text'])
            assert ids==e['ids']==exact(' '+e['text'])
            rows.append(dict(seed=seed,text=e['text'],ids=ids,source_start=e['start'],source_end=e['end']))
    assert clock(c)==0
    (a.dir/'public_bpe.json').write_text(json.dumps(dict(n=len(rows),unique=len({r['text'] for r in rows}),rows=rows),ensure_ascii=False,separators=(',',':'))+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);run(p.parse_args())
