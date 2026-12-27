"""Synthetic tiny Flat plastic-dwell experiment from one exact initial owner.

Each arm restores the same full native runtime and RNG before training. The
existing plastic recovery option is tested, not enabled by default. Extra
physical exposure is a confound; no G3, retention or transfer claim.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch

from tools.probes.cam_native_phase2 import _build
from ziwago.app.data import TokenizedDialogPair
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity


def run_training_fixture(seed,caps=(0,1,2)):
    if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError('Invalid synthetic fixture seed')
    if tuple(sorted(set(caps)))!=tuple(caps) or not caps or caps[0]!=0 or any(type(c) is not int or not 0<=c<=4 for c in caps):
        raise ValueError('Small sorted plastic dwell caps including zero required')
    rng=random.getstate();np_rng=np.random.get_state();torch_rng=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c=_build(seed)
        train=[('What neurons','integrate sensory signals'),('What basal','dendrites'),('What apical','predictions')]
        training_ids=[(c.encode_text(q),c.encode_text(a)) for q,a in train]
        # Whole *tiny* fixture only (no large/G3 checkpoints); clone snapshot
        # outside mutable owner and verify bytes after every restore.
        initial=c.export_runtime_state();pinned=data_sha256(initial);source=runtime_source_sha256();start=int(c.chemistry.tick)
        cases=[GenerationCase('reserve-basal','basal','basal integrate',('dendrites',)),
               GenerationCase('reserve-apical','apical','apical inhibit',('predictions',)),
               GenerationCase('reserve-sensory','sensory','neurons sensory',('integrate',)),
               GenerationCase('reserve-signals','sensory','sensory signals',('neurons',))]
        arms={}
        def restore():
            c.load_runtime_state(initial,remove_missing_attributes=True)
            if _identity(c)!=pinned or data_sha256(initial)!=pinned or c.chemistry.tick!=start or runtime_source_sha256()!=source:
                raise RuntimeError('Plastic dwell initial state not exactly restored')
        try:
            for cap in caps:
                restore()
                pairs=[TokenizedDialogPair('cam_phase3_synthetic_fixture',list(q),list(a),2.5,split='train') for q,a in training_ids]
                trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=['spiking','dendritic','hippocampus'],mesh_recovery_extra_windows=cap)
                post=_identity(c);ticks=int(c.chemistry.tick)-start
                if ticks<=0 or trained['spiking_token_updates']+trained['spiking_eventless_tokens']!=sum(len(a)+1 for _,a in training_ids):
                    raise ValueError('Plastic exposure count or physical clock mismatch')
                free=run_native_generation_probe(c,cases,max_tokens=4,release_adaptation=True,detailed_delivery=True)
                if _identity(c)!=post:raise RuntimeError('Posttraining receiver not restored after free evaluation')
                metrics={k:trained[k] for k in ('spiking_token_updates','spiking_eventless_tokens','spiking_recovered_tokens',
                         'spiking_recovery_extra_windows','spiking_zonal_spike_count','spiking_mesh_winner_count','spiking_readout_applied_delta_norm_sum',
                         'spiking_temporal_encoder_applied_delta_norm_sum','spiking_mesh_vector_encoder_applied_delta_norm_sum')}
                arms[str(cap)]={'work_before_sha256':pinned,'posttraining_sha256':post,'training_physical_ticks':ticks,
                     'training':metrics,'independent_free':free,
                     'onsets_eventful':sum(r['raw_decisions'][0]['eventful'] for r in free['rows']), 'posttraining_restored':True}
        finally:restore()
        return {'seed':seed,'case_count':len(cases),'training_pairs':len(train),'training_targets':sum(len(a)+1 for _,a in training_ids),
                'initial_sha256':pinned,'source_sha256':source,'initial_restored':True,'arms':arms,
                'same_initial_state':True,'extra_physical_exposure_confound':True,'G3_tested':False,'release_permitted':False}
    finally:
        random.setstate(rng);np.random.set_state(np_rng);torch.random.set_rng_state(torch_rng);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and 1–5 unique seeds')
    result={'status':'TINY_SYNTHETIC_TRAINING_DWELL_DIAGNOSTIC_NOT_ACCEPTED','fixtures':[run_training_fixture(seed) for seed in a.seeds],
            'G3_tested':False,'release_permitted':False}
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    for r in result['fixtures']:
        print(r['seed'],[(k,v['training']['spiking_token_updates'],v['training']['spiking_recovered_tokens'],v['training_physical_ticks'],v['independent_free']['completed_correct']) for k,v in r['arms'].items()])


if __name__=='__main__':main()
