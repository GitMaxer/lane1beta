"""Wave18I: source-only Latin-transversal split, independent of teacher tokens.

Prior x!=y split inadvertently withheld one ENTIRE source class for subtraction
law on seed11239. That made native unseen codeword expression impossible.
Choose one held pair per first and second observed factor, with one each of
the three independently acquired posterior classes. The six remaining pairs
cover each observed class twice. Use source posterior only, no teacher/held
labels. This is a fixture correction, not an architectural gain.
"""
import argparse,itertools,json
from pathlib import Path
from hashlib import sha256
from collections import Counter
import numpy as np
from ..blue_wave17_hypergraph.native_candidate import design as original,req
from . import native_repair as base
from . import native_retrieval

def partition(source,seed):
    pairs={}
    for s in source['source_rows']:
        key=tuple(s['cue'].values());p=np.asarray(s['posterior'],float)
        req(len(key)==2 and p.shape==(3,) and np.isfinite(p).all(),'observed source posterior')
        req(p.max()>.6 and (p.max()-np.partition(p,-2)[-2])>.25,'qualified dominant source class')
        pairs[key]=int(p.argmax())
    req(len(pairs)==9 and Counter(pairs.values())==Counter({i:3 for i in range(3)}),'balanced source law inventory')
    candidates=[]
    for perm in itertools.permutations(range(3)):
        held=tuple((i,j)for i,j in enumerate(perm))
        if len({pairs[k]for k in held})==3:candidates.append(held)
    req(bool(candidates),'source-only Latin transversal')
    held=min(candidates,key=lambda v:sha256(f'{seed}:{v}'.encode()).hexdigest())
    req(Counter(v for k,v in pairs.items()if k not in held)==Counter({i:2 for i in range(3)}),'source class training coverage')
    return frozenset(held)

def balanced(seed):
    rows,codes,p=original(seed);held=partition(p,seed)
    for r in rows:
        key=tuple(r['visible']);form=int(r['key'].split('-')[-1])
        r['split']='newpair' if key in held else 'train' if form==0 else 'newform'
    # Teacher labels only checked after partition established; never select
    # another split based on them. If actual source law is wrong, refuse.
    train=Counter(r['answer']for r in rows if r['split']=='train');test=Counter(r['answer']for r in rows if r['split']=='newpair')
    req(len(train)==len(test)==3 and set(train.values())==set(test.values())=={2},'native lexical codebook coverage refused')
    p=dict(p,held_transversal=sorted(held),partition_authority='acquired_source_posterior_only',teacher_coverage_postcheck=dict(train),unseen_coverage_postcheck=dict(test))
    return rows,codes,p

def run(seed,assets,out):
    old=base.design;base.design=balanced
    try:native_retrieval.run(seed,assets,out)
    finally:base.design=old
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.seed,a.assets,a.out)
