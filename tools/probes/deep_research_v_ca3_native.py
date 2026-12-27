#!/usr/bin/env python3
"""Small native CA3 recurrent association intervention, no G3/checkpoint.

Train the owner through ca3_store_pair. Each experimental arm changes ONLY
a cloned association matrix; the auto/sequence matrices and current theta
state remain fixed. This is a causal component intervention, not an approved
native write path or a language-generation test.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from tools.probes.deep_research.native import preview_ca3_native
from tools.probes.deep_research.memory import bounded_ca3_delta,digest


def run(seeds=(42,43,44,45,46),width=32,count=8):
    if width<8 or not 2<=count<width: raise ValueError('invalid fixture dimensions')
    rows=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        for flip in (.5,.15,.05):
            hip=Hippocampus(HippocampusCfg(n_ec=8,n_dg=16,n_ca3=width),seed=seed)
            p=rng.choice([-1.,1.],width)
            keys=p[None,:]*np.where(rng.random((count,width))<flip,-1.,1.)
            # Avoid empty/constant codes without silently accepting them.
            for k in keys:
                if np.all(k==k[0]): k[0]*=-1
            targets=rng.choice([-1.,1.],(count+1,width))
            for v in targets:
                if np.all(v==v[0]): v[0]*=-1
            keys=torch.tensor(keys,dtype=torch.float32)
            targets=torch.tensor(targets,dtype=torch.float32)
            for k,v in zip(keys,targets[:count]): hip.ca3_store_pair(k,v)
            W=hip.w_ca3_assoc.detach().double().numpy().copy()
            k=hip._binarize(keys[0]).double().numpy()
            v=hip._binarize(targets[-1]).double().numpy()
            anchors=np.stack([hip._binarize(key).double().numpy() for key in keys[1:]])
            delta=np.outer(v-W@k,k)/(width-1);np.fill_diagonal(delta,0)
            additive=np.outer(v,k)/width;np.fill_diagonal(additive,0)
            ref=preview_ca3_native(hip,keys[0],targets[-1],list(keys[1:]),snapshot_id=f'fixture:{seed}:{flip}')
            soft=bounded_ca3_delta(W,k,v,anchors)
            # Strict projection abstains on invalid updates, never clips them.
            candidates={'unchanged':W,'hebb_assoc_append':np.clip(W+additive,-1,1),
                        'global_decay_assoc':np.clip(.5*W+additive,-1,1),
                        'row_delta':np.clip(W+delta,-1,1),
                        'protected_or_abstain':ref['candidate'] if ref['admitted_in_reference'] else W,
                        'bounded_ls':soft['candidate']}
            fixed_auto=hip.w_ca3.clone();fixed_seq=hip.w_ca3_seq.clone()
            expected=torch.stack([hip._binarize(t) for t in targets])
            for name,matrix in candidates.items():
                clone=copy.deepcopy(hip);clone.w_ca3_assoc=torch.as_tensor(matrix,dtype=hip.w_ca3_assoc.dtype).clone()
                for encoding in ('bipolar','binary'):
                    correct=stale=ties=0
                    current_margin=None
                    for i,key in enumerate(keys):
                        q=key if encoding=='bipolar' else (key>0).float()
                        raw=clone.ca3_retrieve(q)
                        predicted=2*raw-1
                        sims=(expected@predicted)/width
                        target_id=count if i==0 else i
                        winners=torch.nonzero(sims==sims.max()).flatten().tolist()
                        ties+=len(winners)>1
                        if i==0:
                            current_margin=float(sims[count]-sims[0])
                            current_correct=winners==[count]
                            stale=winners==[0]
                        else: correct+=winners==[target_id]
                    assert torch.equal(clone.w_ca3,fixed_auto) and torch.equal(clone.w_ca3_seq,fixed_seq)
                    rows.append({'seed':seed,'flip':flip,'method':name,'encoding':encoding,
                        'current_correct':bool(current_correct),'stale_correct':bool(stale),
                        'current_vs_stale_margin':current_margin,'protected_correct':int(correct),
                        'protected_total':count-1,'ties':int(ties),
                        'projection_admitted':ref['admitted_in_reference'],'projection_reasons':ref['reasons'],
                        'association_sha256':digest(matrix)})
            assert np.array_equal(hip.w_ca3_assoc.detach().double().numpy(),W)
            assert torch.equal(hip.w_ca3,fixed_auto) and torch.equal(hip.w_ca3_seq,fixed_seq)
    return {'schema':'ziwago.research_v.native_ca3_component.v1','fixture_width':width,'pairs':count,
            'rows':rows,'release_permitted':False,'native_write_performed':False,
            'claim':'small native recurrent recall with cloned association-only intervention; no speech'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    result=run()
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(f"rows={len(result['rows'])} release_permitted=false")
    return 0

if __name__=='__main__': raise SystemExit(main())
