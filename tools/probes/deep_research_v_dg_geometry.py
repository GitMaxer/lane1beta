#!/usr/bin/env python3
"""Measure read-only native DG address separation on correlated fixture inputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from tools.probes.deep_research.native import preview_dg_geometry


def run(seeds=(42,43,44,45,46),count=32):
    records=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        hip=Hippocampus(HippocampusCfg(),seed=seed)
        usage=hip.dg_usage.clone()
        for flip in (.5,.15,.05,.01):
            proto=rng.choice([-1.,1.],64)
            keys=proto[None,:]*np.where(rng.random((count,64))<flip,-1.,1.)
            result=preview_dg_geometry(hip,torch.tensor(keys,dtype=torch.float32),snapshot_id=f'fixture:{seed}:{flip}')
            tri=np.triu_indices(count,1)
            records.append({'seed':seed,'flip':flip,'count':count,
                            'raw_unique':len({tuple(row) for row in keys}),
                            'dg_unique':result['dg_unique'],'informative_ca3_unique':result['informative_ca3_unique'],
                            'uninformative_ca3':result['uninformative_ca3'],
                            'ec_mean_cosine':float(result['ec_cosine'][tri].mean()),
                            'dg_mean_cosine':float(result['dg_cosine'][tri].mean()),
                            'ca3_mean_cosine':None if result['ca3_cosine'] is None else float(result['ca3_cosine'][tri].mean())})
        assert torch.equal(usage,hip.dg_usage)
    return {'schema':'ziwago.research_v.native_dg_geometry.v1','records':records,
            'release_permitted':False,'claim':'native feedforward address geometry, no meaning or recurrent recall'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(1)
    args.output.write_text(json.dumps(run(),indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return 0
if __name__=='__main__': raise SystemExit(main())
