"""Synthetic tiny Flat onset/dwell frontier; no real checkpoint or G3 claim."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import tempfile
import numpy as np
import torch

from tools.probes.cam_native_phase2 import _build
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase
from ziwago.organism.trace_anchor import save_trace_anchor
from ziwago.research.cam_delivery_frontier import run_delivery_frontier


def run_fixture(seed, caps=(0,1,2,4)):
    if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError('Invalid fixture seed')
    rng=random.getstate();np_rng=np.random.get_state();torch_rng=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c=_build(seed)
        train=[('What neurons','integrate sensory signals'),('What basal','dendrites'),('What apical','predictions')]
        pairs=[TokenizedDialogPair('cam_phase3_synthetic_fixture',c.encode_text(q),c.encode_text(a),2.5,split='train') for q,a in train]
        trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=['spiking','dendritic','hippocampus'])
        cases=[GenerationCase('reserve-basal','basal','basal integrate',('dendrites',)),
               GenerationCase('reserve-apical','apical','apical inhibit',('predictions',)),
               GenerationCase('reserve-sensory','sensory','neurons sensory',('integrate',)),
               GenerationCase('reserve-signals','sensory','sensory signals',('neurons',))]
        with tempfile.TemporaryDirectory(prefix='cam_phase3_') as tmp:
            path=Path(tmp)/'anchor.pt'; anchor=save_trace_anchor(c,path)
            result=run_delivery_frontier(c,cases,anchor_path=path,anchor_receipt=anchor,disposable=True,dwell_caps=caps,
                                         max_tokens=4,max_physical_ticks=8192,max_seconds=300.)
        return dict(seed=seed,training_pairs=len(pairs),training_spiking_updates=trained['spiking_token_updates'],
                    training_eventless_tokens=trained['spiking_eventless_tokens'],report=result)
    finally:
        random.setstate(rng);np.random.set_state(np_rng);torch.random.set_rng_state(torch_rng);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--caps',type=int,nargs='+',default=[0,1,2,4]);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and 1–5 unique fixture seeds')
    result={'status':'TINY_SYNTHETIC_NATIVE_DIAGNOSTIC_NOT_ACCEPTED','fixtures':[run_fixture(s,tuple(a.caps)) for s in a.seeds],
            'G3_tested':False,'release_permitted':False}
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    for fixture in result['fixtures']:
        print(fixture['seed'],[(k,v['summary']['eventful_onsets'],v['summary']['completed_correct'],v['physical_ticks']) for k,v in fixture['report']['arms'].items()])


if __name__=='__main__':main()
