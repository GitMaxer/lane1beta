"""Tiny real Flat yoked exposure-versus-SLL-credit study, synthetic only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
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
from ziwago.research.cam_yoked_training import yoked_training_trial,plan_from_pilot,training_manifest
from ziwago.research.cam_eos_opportunities import summarize_eos_opportunities


def _physiology(core):
    """Observed posttraining state, not a causal swap or reset."""
    pools=[c.pyr for c in core.moe_cortex.columns]
    def stack(name):return torch.cat([getattr(p,name).detach().float().reshape(-1) for p in pools])
    offset=stack('theta')-stack('theta_base');vs=stack('v_s');base=stack('theta_base');refr=stack('refr')
    return {'chemistry':asdict(core.chemistry.s),'phase':str(core.chemistry.phase),
            'mean_fast_threshold_offset':float(offset.mean()),'mean_slow_threshold':float(base.mean()),
            'mean_somatic_voltage':float(vs.mean()),'refractory_fraction':float((refr>0).float().mean()),
            'mean_cell_energy':float(stack('energy').mean()),'core_counters_tick':int(core.chemistry.tick),
            'physiology_tensor_sha256':data_sha256([stack(n) for n in ('theta','theta_base','v_s','v_d','v_a','refr','energy','r_ip','ip_gain')])}


def run_phase4(seed):
    if type(seed) is not int or not 0<=seed<=2**32-1:raise ValueError('Invalid tiny seed')
    rng=random.getstate();np_rng=np.random.get_state();torch_rng=torch.random.get_rng_state();threads=torch.get_num_threads()
    try:
        c=_build(seed)
        train=[('What neurons','integrate sensory signals'),('What basal','dendrites'),('What apical','predictions')]
        training_ids=[(c.encode_text(q),c.encode_text(a)) for q,a in train]
        modules=['spiking','dendritic','hippocampus']
        def make_pairs():return [TokenizedDialogPair('cam_phase4_synthetic_fixture',list(q),list(a),2.5,split='train') for q,a in training_ids]
        training_sha=training_manifest(make_pairs(),modules,1,'native'); positions=tuple(p for _,a in training_ids for p in range(len(a)+1))
        initial=c.export_runtime_state();pinned=data_sha256(initial);source=runtime_source_sha256();start=int(c.chemistry.tick)
        cases=[GenerationCase('reserve-basal','basal','basal integrate',('dendrites',)),
               GenerationCase('reserve-apical','apical','apical inhibit',('predictions',)),
               GenerationCase('reserve-sensory','sensory','neurons sensory',('integrate',)),
               GenerationCase('reserve-signals','sensory','sensory signals',('neurons',))]
        arms={};plan=None
        def restore():
            c.load_runtime_state(initial,remove_missing_attributes=True)
            if _identity(c)!=pinned or data_sha256(initial)!=pinned or c.chemistry.tick!=start or runtime_source_sha256()!=source:
                raise RuntimeError('Exact initial tiny state not restored')
        try:
            for name,mode,cap in [('baseline','observe',0),('pilot','observe',1),('yoked_active','active',0),('yoked_sham','sham',0),('yoked_hold_eos','hold_eos',0),('yoked_hold_content','hold_content',0)]:
                restore()
                pairs=make_pairs()
                with yoked_training_trial(c,mode=mode,positions=positions,training_sha256=training_sha,
                                           anchor_sha256=pinned,source_sha256=source,disposable=True,
                                           plan=plan if mode!='observe' else None) as rows:
                    trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=modules,mesh_recovery_extra_windows=cap)
                if name=='pilot':plan=plan_from_pilot(rows,training_sha)
                ticks=int(c.chemistry.tick)-start; post=_identity(c); physiology=_physiology(c)
                if sum(r['updated'] for r in rows)!=trained['spiking_token_updates'] or ticks<=0:
                    raise ValueError('Native training receipt does not match wave counters')
                free=run_native_generation_probe(c,cases,max_tokens=4,release_adaptation=True,detailed_delivery=True)
                recovery_free=run_native_generation_probe(c,cases,max_tokens=4,release_adaptation=True,recovery_windows=1,detailed_delivery=True)
                free['eos_summary']=summarize_eos_opportunities(free['rows'])
                recovery_free['eos_summary']=summarize_eos_opportunities(recovery_free['rows'])
                if _identity(c)!=post:raise RuntimeError('Posttraining independent evaluation did not restore exact state')
                arms[name]=dict(training_physical_ticks=ticks,training_window_ticks=sum(sum(r['window_ticks']) for r in rows),
                    training_updates=trained['spiking_token_updates'],training_eventless=trained['spiking_eventless_tokens'],
                    training_held_credit=sum(r['recovery_credit_held'] for r in rows),direct_recovery=sum(r['direct_recovery'] for r in rows),
                    primary_event_with_extra=sum(r['primary_event_with_extra'] for r in rows),preserved_ordinary_credit=sum(r['first_window_eventful'] and r['updated'] for r in rows),
                    training_rows=rows,posttraining_sha256=post,posttraining_physiology=physiology,posttraining_restored=True,free=free,recovery_free=recovery_free)
        finally:restore()
        p,a,h=[arms[k] for k in ('pilot','yoked_active','yoked_sham')]
        matched=all(all(x['window_ticks']==y['window_ticks'] and x['frame_tick_ids']==y['frame_tick_ids']
                        for x,y in zip(p['training_rows'],arm['training_rows'],strict=True))
                    for key,arm in arms.items() if key.startswith('yoked_'))
        if not matched or any(p['training_physical_ticks']!=arm['training_physical_ticks'] for key,arm in arms.items() if key.startswith('yoked_')):
            raise ValueError('Yoked arms did not match physical exposure exactly')
        # Matched cadence is not a claim that later states/events are identical.
        first_diverged=next((x['index'] for x,y in zip(a['training_rows'],h['training_rows'],strict=True)
                            if x['source_frame_sha256']!=y['source_frame_sha256']),None)
        first_held=next((r['index'] for r in h['training_rows'] if r['recovery_credit_held']),None)
        factorial={}
        # Treatment contrasts on all paired case exposures. EOS margins are
        # compared only where the same legal onset is actually eventful.
        names=['yoked_active','yoked_hold_eos','yoked_hold_content','yoked_sham']
        for policy in ('free','recovery_free'):
            per_case=[]
            for i,case in enumerate(cases):
                values={k:arms[k][policy]['rows'][i] for k in names}
                outcomes={k:int(v['completed_correct']) for k,v in values.items()}
                margins={k:v['eos_opportunities']['rows'][0]['eos_margin'] for k,v in values.items()}
                def contrast(y):
                    return {'extra_eos_credit_effect':y['yoked_active']-y['yoked_hold_eos'],
                            'extra_content_credit_effect':y['yoked_active']-y['yoked_hold_content'],
                            'interaction':y['yoked_active']-y['yoked_hold_eos']-y['yoked_hold_content']+y['yoked_sham']}
                per_case.append({'case_id':case.case_id,'completed_correct':outcomes,'outcome_contrast':contrast(outcomes),
                                 'legal_onset_margin':margins,'margin_contrast':contrast(margins) if all(v is not None for v in margins.values()) else None})
            factorial[policy]=per_case
        return {'seed':seed,'status':'MATCHED_PHYSICAL_EXPOSURE_DIAGNOSTIC_NOT_ACCEPTED','initial_sha256':pinned,
                'source_sha256':source,'initial_restored':True,'training_sha256':training_sha,'plan':asdict(plan),'matched_window_tick_ids':matched,
                'first_observed_event_divergence':first_diverged,'first_held_credit':first_held,'arms':arms,'credit_factorial':factorial,
                'ordinary_credit_rule_preserved':True,'equal_later_state_claimed':False,'G3_tested':False,'release_permitted':False}
    finally:
        random.setstate(rng);np.random.set_state(np_rng);torch.random.set_rng_state(torch_rng);torch.set_num_threads(threads)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink() or not 1<=len(a.seeds)<=5 or len(set(a.seeds))!=len(a.seeds):p.error('Require unused report and 1–5 unique fixture seeds')
    result={'status':'TINY_SYNTHETIC_YOKED_CREDIT_DIAGNOSTIC_NOT_ACCEPTED','fixtures':[run_phase4(seed) for seed in a.seeds],
            'G3_tested':False,'release_permitted':False}
    with a.out.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
    for r in result['fixtures']:
        print(r['seed'],[(k,v['training_updates'],v['training_held_credit'],v['training_physical_ticks'],v['free']['completed_correct']) for k,v in r['arms'].items()])


if __name__=='__main__':main()
