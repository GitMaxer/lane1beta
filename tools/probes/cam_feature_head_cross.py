"""Offline 2x2 native observed free-prefix feature/readout crossing.
No live head swaps, no forced prefixes, no target passed to native generation.
"""
import argparse,json
from pathlib import Path
import torch
from tools.probes.cam_native_phase66 import build_scaled
from tools.probes.cam_native_phase9 import curriculum,_wave,_same_exposure,POLICIES,MODULES,inventory
from tools.probes.cam_native_phase37 import capture_wave
from tools.probes.cam_scaled_historic_blind_probe import step_wave,donor_from_dev
from ziwago.research.cam_context_transport import context_transport_trial
from ziwago.research.cam_quiet import settle_quiet,QuietPolicy,protected_witness
from ziwago.research.cam_stepwise import _identity
from ziwago.evaluation.native_generation_probe import run_native_generation_probe
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256

def observe(c,old):
    anchor=_identity(c);loop=c.spiking_language_loop;W=loop.w_projector.detach().clone()
    tokens=list(loop.token_ids);assert getattr(loop,'decoder_axis',None) is None and W.dtype==torch.float32 and W.device.type=='cpu'
    rows=[]
    with c.evaluation_context(strict_content=True):
        settle=settle_quiet(c,QuietPolicy(8,.10));prepared=_identity(c);witness=protected_witness(c)
        for p in old:
            for case in (p.stop,p.go):
                with context_transport_trial(c,POLICIES['native']) as trace:
                    report=run_native_generation_probe(c,(case,),max_tokens=5,release_adaptation=True,detailed_delivery=True)
                r=report['rows'][0];reference=r['canonical_reference'];assert reference['available']
                actual=[]
                assert len(trace['rows'])==len(r['raw_decisions'])
                for a,b in zip(trace['rows'],r['raw_decisions'],strict=True):
                    x=a['vectors']['features'].to(W);z=a['vectors']['logits'];assert x.ndim==1 and torch.equal(x@W,z)
                    assert data_sha256(z)==b['raw_logits_sha256'] and a['position']==b['position'] and a['eventful']==b['eventful']
                    assert a['physical_tick_ids']==b['physical_observation']['frame_ticks']
                    actual.append(dict(position=a['position'],prefix=a['prefix'],eventful=a['eventful'],feature=x.tolist(),
                        feature_sha256=data_sha256(x),logits=z.tolist(),logits_sha256=data_sha256(z),ticks=a['physical_tick_ids']))
                rows.append(dict(case_id=case.case_id,family_id=case.family_id,physical_ticks=r['physical_ticks'],
                     completed_correct=r['completed_correct'],native_output=r['observed_output'],
                     canonical=reference,actual=actual))
                assert _identity(c)==prepared
        assert protected_witness(c)==witness
    assert _identity(c)==anchor
    return dict(anchor_sha256=anchor,W=W.tolist(),W_sha256=data_sha256(W),tokens=tokens,rows=rows,settle_ticks=settle['physical_ticks'])

def run(seed,donor):
    c,old=build_scaled(seed);wave,_,_=inventory();source=runtime_source_sha256()
    origin=c.export_runtime_state();initial=data_sha256(origin)
    assert source==donor['source_sha256']
    def restore(state,digest):
        c.load_runtime_state(state,remove_missing_attributes=True);assert _identity(c)==digest
    try:
        # Exact LXXX same seed and curriculum; no new hyperparameter choice.
        make,indices=curriculum(c,old,1,'cam_scaled_historic_margin_old')
        pilot,plan=_wave(c,make,indices,1,initial,source,policy=POLICIES['native'],contrast=0.,pilot=True)
        restore(origin,initial)
        old_train=capture_wave(c,make,indices,initial,source,plan);_same_exposure(pilot,old_train)
        state=c.export_runtime_state();anchor=data_sha256(state);bank=data_sha256(c.spiking_language_loop.cam_event_replay_bank)
        before=observe(c,old);make,indices=curriculum(c,wave[:4],1,'cam_scaled_historic_margin_new')
        pilot,plan=_wave(c,make,indices,2,anchor,source,policy=POLICIES['native'],contrast=0.,pilot=True)
        restore(state,anchor);arms={}
        for mode in ('native','random','blind_shuffle'):
            t=step_wave(c,make,indices,2,anchor,source,plan,mode,bank,seed,donor);_same_exposure(pilot,t)
            observed=observe(c,old);assert observed['tokens']==before['tokens']
            assert observed['W_sha256']==t['steps']['end_W_sha256']
            arms[mode]=dict(training_end_W_sha256=t['steps']['end_W_sha256'],training_ticks=t['physical_ticks'],after=observed)
            print(seed,mode,len(observed['rows']),sum(r['completed_correct'] for r in observed['rows']),flush=True)
            restore(state,anchor)
        return dict(seed=seed,source_sha256=source,before=before,arms=arms,old_training_ticks=old_train['physical_ticks'],initial_restored=True)
    finally:restore(origin,initial)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--donor',required=True,type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[821,823,827]);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    d=json.loads(a.donor.read_text());donor=d['donor'];assert donor==donor_from_dev(d['fixtures'])
    assert not a.out.exists() and len(a.seeds)==len(set(a.seeds)) and set(a.seeds)<={821,823,827}
    rows=[run(s,donor) for s in a.seeds]
    with a.out.open('x') as f:json.dump(dict(status='ACTUAL_LXXX_FREE_FEATURE_HEAD_CROSS_CAPTURE',fixtures=rows,donor_sha256=data_sha256(donor),G3_tested=False,release_permitted=False),f,separators=(',',':'),allow_nan=False)
if __name__=='__main__':main()
