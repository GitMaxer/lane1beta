"""M69 disjoint original-sentence families for SICK research.
Connected components include generated sentence, its original source
sentence, and pair edges. No exact original or generated text leakage.
Not the official benchmark split, separately reported.
"""
from pathlib import Path
from hashlib import sha256
import csv
from collections import defaultdict
import numpy as np
from .sick_semantic_prior import SICK_SHA
def split(path,seed):
    if sha256(Path(path).read_bytes()).hexdigest()!=SICK_SHA:raise ValueError('SICK pin')
    with open(path,encoding='utf-8') as f:raw=list(csv.DictReader(f,delimiter='\t'))
    parent={}
    def find(x):
        parent.setdefault(x,x)
        while x!=parent[x]:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    for r in raw:
        a,b=r['sentence_A'],r['sentence_B'];union(a,b);union(a,r['sentence_A_original']);union(b,r['sentence_B_original'])
    groups=defaultdict(list)
    for r in raw:groups[find(r['sentence_A'])].append(r)
    ordered=sorted(groups.values(),key=lambda g:-len(g));rng=np.random.default_rng(seed);tail=list(rng.permutation(len(ordered)-1)+1)
    target=dict(TRAIN=int(.60*len(raw)),TRIAL=int(.15*len(raw)),TEST=len(raw)-int(.60*len(raw))-int(.15*len(raw)))
    out={'TRAIN':list(ordered[0]),'TRIAL':[],'TEST':[]};counts={'TRAIN':1,'TRIAL':0,'TEST':0}
    for i in tail:
        key=max(out,key=lambda p:(target[p]-len(out[p]))/target[p]);out[key].extend(ordered[i]);counts[key]+=1
    def textset(rows):return {r[k] for r in rows for k in ('sentence_A','sentence_B','sentence_A_original','sentence_B_original')}
    keys=list(out)
    assert all(not textset(out[a])&textset(out[b]) for i,a in enumerate(keys) for b in keys[i+1:])
    rows={k:[(r['sentence_A'],r['sentence_B'],float(r['relatedness_score']),r['entailment_label']) for r in v] for k,v in out.items()}
    return rows,dict(components=len(groups),largest=len(ordered[0]),component_counts=counts,pair_counts={k:len(v) for k,v in out.items()},source_and_generated_overlap=0)
