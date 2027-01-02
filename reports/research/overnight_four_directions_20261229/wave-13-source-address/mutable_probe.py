"""Exact incremental index lifecycle over real captured source binary reference patterns."""
import argparse,json,random
from pathlib import Path
import torch
from packed import pack,flat_knn
from mutable_index import MutableMIH
from competition import bipolar
def run(path):
    d=json.load(open(path))['result'];x=bipolar(torch.tensor([r['frozen_cue'] for r in d['rows']]))
    codes={r['eid']:pack(x[i]) for i,r in enumerate(d['rows'])}
    idx=MutableMIH();rng=random.Random(d['seed']);active={};counts=dict(insert=0,remove=0,replace=0,exact=0,stale_rejected=0)
    queries=[codes[r['eid']] for r in d['queries']]
    def verify():
        assert idx.codes==active
        for q in queries:
            out=idx.radius(q,22,5,expected_epoch=idx.epoch)['ranked']
            assert out==[r for r in flat_knn(active,q,5) if r[0]<=22]
            counts['exact']+=1
    for i,c in codes.items():
        old_epoch=idx.epoch;idx.edit(i,c,old_epoch);active[i]=c;counts['insert']+=1
        if i%7==0:verify()
        try:idx.radius(c,22,expected_epoch=old_epoch)
        except ValueError:counts['stale_rejected']+=1
        else:raise AssertionError('stale query')
    verify()
    # Actual historical source populations are used as replacement codes, not
    # claims about native owners changing identity; index-only migration control.
    for i in rng.sample(list(codes),12):
        idx.edit(i,None,idx.epoch);active.pop(i);counts['remove']+=1;verify()
    for i in rng.sample(list(active),10):
        code=codes[rng.choice(list(codes))]
        was=idx.epoch;idx.edit(i,code,idx.epoch);active[i]=code
        if idx.epoch!=was:counts['replace']+=1
        verify()
    return dict(seed=d['seed'],counts=counts,final_owners=len(active),epoch=idx.epoch)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);out=[run(p) for p in a.paths];a.out.write_text(json.dumps(out,indent=2)+'\n');print(out)
