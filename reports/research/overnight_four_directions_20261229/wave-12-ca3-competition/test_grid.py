import json
from pathlib import Path
import torch
from ziwago.config import HippocampusCfg
from ziwago.memory.hippocampus import Hippocampus
from grid_sensitivity import features
from probe import sha
ROOT=Path(__file__).parent

def test_observed_native_feedforward_replay_parity():
    for seed in (135,137):
        d=json.loads((ROOT/f'factor_{seed}.json').read_text())['result']
        h=Hippocampus(HippocampusCfg(),seed+204)
        for r in d['rows']:
            for f in r['old_frames']:
                ec,dg,_=features(h,f['relay']['values'],1.,5)
                assert sha(ec)==f['ec_sha'] and sha(dg)==f['dg_sha']

def test_constant_grid_similarity_is_not_identity():
    h=Hippocampus(HippocampusCfg(),1)
    x=torch.rand(64);y=torch.rand(64)
    e1,d1,c1=features(h,x,0.,5);e2,d2,c2=features(h,y,0.,5)
    assert torch.equal(e1,e2) and torch.equal(d1,d2) and torch.equal(c1,c2)
