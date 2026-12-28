"""Attest explicit synthetic presentation trajectories at actual native episode writes."""
from __future__ import annotations
import argparse,copy,json
from pathlib import Path
import torch

from tools.probes.cam_native_phase6 import _build_forks
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_chronological_replay import ReplayPolicy,chronological_replay_trial
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_stepwise import _identity
from ziwago.memory.hippocampus import _episode_chronology
from ziwago.memory.address_diagnostics import audit_chronological_replay_candidate

MODULES=['spiking','dendritic','hippocampus'];MODE='consistent'
SPECS=(('neurons sensory','integrate signals'),('basal apical','dendrites'),('integrate signals','sensory signals'),
       ('dendrites basal','apical'),('sensory signals','predictions'),('apical neurons','basal'),
       ('predictions bottom-up','top-down'),('basal neurons','dendrites signals'))

def run(seed):
    c,*_=_build_forks(seed)
    pairs=[TokenizedDialogPair('cam_xxi_explicit_synthetic_presentation',c.encode_text(q),c.encode_text(a),2.5,split='train') for q,a in SPECS]
    declarations=tuple((f'presentation-{i%2}',i//2) for i in range(len(pairs)))
    source=runtime_source_sha256();initial=c.export_runtime_state();sha=data_sha256(initial);tick=int(c.chemistry.tick)
    manifest=training_manifest(pairs,MODULES,1,MODE)
    def restore():
        c.load_runtime_state(initial,remove_missing_attributes=True)
        if _identity(c)!=sha or int(c.chemistry.tick)!=tick:raise RuntimeError('Native origin not restored')
    try:
        # Unscoped native baseline deliberately does not infer a trajectory.
        b=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        h=c.life.hippo.episodic
        baseline=dict(ticks=int(c.chemistry.tick)-tick,episodes=len(h.episodes),attested=sum(_episode_chronology(e) is not None for e in h.episodes))
        restore()
        with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as queries, episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=sha,source_sha256=source,disposable=True) as chronology:
            trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
        h=c.life.hippo.episodic;pinned=_identity(c)
        actual=[_episode_chronology(e) for e in h.episodes];diagnostic=audit_chronological_replay_candidate(h)
        if _identity(c)!=pinned:raise RuntimeError('Chronology diagnostic mutated Flat')
        # Separate isolated cloned native hippocampal owner; no physical Flat
        # sleep or cortex learning is implied. Measure real SWR sequence writes.
        clone=copy.deepcopy(h);reports=[]
        with chronological_replay_trial(clone,ReplayPolicy('chronological'),disposable=True) as replay_rows:
            for _ in range(4):
                report={};out=clone.sleep_cycle(cortical_write=lambda e,g:None,adenosine=1.,ach=.1,rem=False,transition_policy='provenance_only',transition_report=report)
                reports.append(dict(replayed=out['replayed'],gate=out['swr_gate_open'],report=report))
        if _identity(c)!=pinned:raise RuntimeError('Cloned replay mutated Flat')
        return dict(seed=seed,source_sha256=source,manifest=manifest,baseline=baseline,training_ticks=int(c.chemistry.tick)-tick,
                    updates=trained['spiking_token_updates'],query_receipts=queries,chronology=chronology,resident_chronology=actual,
                    preflight=diagnostic,replay_clone_rows=replay_rows,replay_clone_reports=reports,flat_swr_executed=False)
    finally:restore()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[17,31,53]);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    if a.out.exists():p.error('Unused output')
    f=[]
    for seed in a.seeds:
        r=run(seed);f.append(r);print(seed,r['baseline'],len(r['resident_chronology']),sum(x is not None for x in r['resident_chronology']),r['preflight']['attested_bank_pairs'],sum(w['report']['accepted'] for w in r['replay_clone_reports']),flush=True)
    with a.out.open('x') as out:json.dump(dict(status='EXPLICIT_NATIVE_EPISODE_PROVENANCE_DIAGNOSTIC_NOT_ACCEPTED',fixtures=f,release_permitted=False,G3_tested=False),out,indent=2,allow_nan=False)
if __name__=='__main__':main()
