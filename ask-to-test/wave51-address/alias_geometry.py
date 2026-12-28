"""Actual native BPE sign-code swap geometry, wider fixed panel.
The filler cancels exactly in the product; a swap at separation d aliases iff
P^d(a*b)==a*b. Report structure only; not learned behavior or prevalence.
"""
import argparse,json,random
from collections import Counter
import itertools
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.cognition.language.role_address import bind_request
from ziwago.organism.trainer_handoff import runtime_source_sha256
from long_period_control import position_mapping,bind_request_long_period
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--seed',type=int,required=True)
a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
words='red blue green yellow black white orange purple cat dog bird fish cup plate bowl glass left right up down first last before after give take put carry find hide open close'.split()
ids=[c.encode_text(w) for w in words]
assert all(len(x)==1 for x in ids) and len({x[0] for x in ids})==len(words),ids
vectors=[c.get_vec64(x[0]).detach().cpu().contiguous() for x in ids]
assert all(v.numel()==64 and v.norm()>0 and torch.isfinite(v).all() for v in vectors)
signs=torch.stack([torch.where(x>=0,1,-1) for x in vectors])
pairs=list(itertools.combinations(range(len(words)),2))
prod=torch.stack([signs[i]*signs[j] for i,j in pairs])
raw={'source_commit':'01d384e2e186c125274031b0a93ace82113ae7d0','runtime_source_sha':runtime_source_sha256(),'seed':a.seed,'words':words,'ids':[x[0] for x in ids],'signs':signs.tolist(),'total_pairs':len(pairs),'identical_primitive_sign_pairs':int((prod==1).all(dim=1).sum()),'rates':{}}
for mode in ('stock','long_period'):
    out={}
    for d in range(1,128):
        mapping=torch.tensor([(j+d*7)%64 for j in range(64)] if mode=='stock' else position_mapping(d))
        # P^d maps coordinates to the fixed destination indices.
        dist=(prod[:,mapping]!=prod).sum(dim=1)
        # Exact two-token+common-filler code arithmetic witnesses on first
        # and last pair at each d; full panel by algebra of canceled filler.
        for i,j in (pairs[0],pairs[-1]):
            x=signs[i].tolist(); y=signs[j].tolist(); f=signs[2].tolist()
            binder=bind_request if mode=='stock' else bind_request_long_period
            u=binder([x]+[f]*(d-1)+[y]);v=binder([y]+[f]*(d-1)+[x])
            expected=int((torch.tensor(u)!=torch.tensor(v)).sum())
            exact=int(((signs[i]*signs[j])[mapping]!=(signs[i]*signs[j])).sum())
            assert expected==exact
        out[str(d)]={'distance_histogram':dict(sorted(Counter(dist.tolist()).items())),'alias_pairs':int((dist==0).sum()),'minimum_hamming':int(dist.min()),'mean_hamming':float(dist.float().mean())}
    raw['rates'][mode]=out
print(json.dumps(raw,allow_nan=False))
c.close()
