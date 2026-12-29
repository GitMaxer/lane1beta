#!/usr/bin/env python3
"""V668: actual readout/owner crossover, including exact EOS column swaps.

Research-only. No target is sent into generation and no score is altered in
an observer. Mixed W matrices are interventions, never candidate selection.
"""
from __future__ import annotations
import argparse, sys, time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_full_vocab_retention import digest
from tools.probes.native_split_local_v619 import memory_pin
from tools.probes.deep_research.native_event_recovery import weight_pins
from tools.probes.deep_research.native_mode_generation import evaluate_mode
from tools.probes.native_source_reorder_canary_v665 import run


def mixed_weight(content, eos_from, col):
    if (content.ndim!=2 or content.shape!=eos_from.shape or content.dtype!=eos_from.dtype
        or content.device!=eos_from.device or type(col) is not int or not 0<=col<content.shape[1]):
        raise ValueError('incompatible W columns')
    result=content.detach().clone()
    result[:,col].copy_(eos_from[:,col])
    return result


def score_parts(tokens, logits, eos):
    if logits.shape!=(len(tokens),) or len(tokens)<2 or eos not in tokens or not bool(torch.isfinite(logits).all()):
        raise ValueError('invalid native vocabulary scores')
    ci=tokens.index(eos)
    other=logits.detach().clone();other[ci]=-torch.inf
    rival=int(other.argmax())
    return dict(eos=float(logits[ci]),rival=float(other[rival]),rival_id=tokens[rival],
                margin=float(logits[ci]-other[rival]),winner=tokens[int(logits.argmax())])


@contextmanager
def observe_reads(core):
    """Record actual full vocabulary scores, feature hash, and physical receipt."""
    name='_language_token_distribution';original=getattr(core,name)
    had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def observer(*args,**kwargs):
        prefix=list(args[1] if len(args)>1 else kwargs['prefix'])
        pos=args[2] if len(args)>2 else kwargs['pos']
        tok,logits,out,l5=original(*args,**kwargs)
        loop=core.spiking_language_loop;eventful=loop.last_spike_nonzero
        x=loop.decoder_input(loop.last_features).detach()
        reconstructed=x@loop.w_projector
        error=float((logits-reconstructed).abs().max())
        if eventful and not torch.allclose(logits,reconstructed,rtol=1e-5,atol=2e-6):
            raise RuntimeError('observed native scores differ from feature readout')
        rows.append(dict(position=pos,prefix=list(prefix),eventful=eventful,
                         feature_sha256=data_sha256(x),score_sha256=data_sha256(logits),
                         physical_tick_ids=[f.tick_id for f in out.zone_event_frames],
                         reconstruct_max_abs=error,**score_parts(tok,logits,core.eos_token_id)))
        return tok,logits,out,l5
    setattr(core,name,observer)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def crossover(*,core,initial,candidate,cases,state,save):
    loop=core.spiking_language_loop;col=loop.token_to_col[core.eos_token_id]
    snapshots={'pre':initial,'post':candidate}
    snap_hash={k:data_sha256(v) for k,v in snapshots.items()}
    W={k:v['spiking_language_loop']['w_projector'].detach().clone() for k,v in snapshots.items()}
    altered={'pre':W['pre'],'post':W['post'],
             'post_content_pre_eos':mixed_weight(W['post'],W['pre'],col),
             'pre_content_post_eos':mixed_weight(W['pre'],W['post'],col)}
    def pin():return dict(owner=digest(core),nonW=digest(core,omit_W=True),weights=weight_pins(core),source=memory_pin(core))
    baselines={}
    for k,snapshot in snapshots.items():
        core.load_runtime_state(snapshot,remove_missing_attributes=True)
        p=pin();expected=state['behavior']['pre' if k=='pre' else 'candidate']['pins']
        if any(p[a]!=expected[a] for a in ('owner','weights','source')) or not torch.equal(loop.w_projector,W[k]):
            raise RuntimeError('baseline restore differs from measured V667 diagonal')
        baselines[k]=p
    def restore(k):
        core.load_runtime_state(snapshots[k],remove_missing_attributes=True)
        if pin()!=baselines[k] or data_sha256(snapshots[k])!=snap_hash[k]:raise RuntimeError('snapshot restoration failed')
    state['crossover']=dict(snapshot_hashes=snap_hash,baselines=baselines,eos_column=col,
           weights={k:data_sha256(v) for k,v in altered.items()},cells={},release_permitted=False)
    save()
    try:
        # Both genuine W states and both orthogonal column swaps on each physical owner.
        for owner in ('pre','post'):
            for weights in altered:
                before=time.monotonic();restore(owner);base=pin()
                with torch.no_grad():loop.w_projector.copy_(altered[weights])
                p=pin()
                if p['nonW']!=base['nonW'] or p['source']!=base['source'] or any(p['weights'][k]!=v for k,v in base['weights'].items() if k!='projector') or p['weights']['projector']!=data_sha256(altered[weights]):
                    raise RuntimeError('unintended mutation in W crossover')
                reports={}; reads={}
                with ExternalEvaluationBackupCache() as cache:
                    for group,items in cases.items():
                        with observe_reads(core) as observed:
                            reports[group]=evaluate_mode(core,items,'phase',cache=cache,max_tokens=8,max_seconds=180)
                        at=0;rows=[]
                        for row in reports[group]['rows']:
                            n=len(row['raw_decisions']);rec=observed[at:at+n];at+=n
                            if not rec or rec[0]['position']!=0:raise RuntimeError('missing first free read')
                            prefix=[]
                            for a,b in zip(rec,row['raw_decisions'],strict=True):
                                raw=b['raw_eos'];physical=b['physical_observation']
                                if a['position']!=b['position'] or a['prefix']!=prefix or a['eventful']!=raw['available'] or a['physical_tick_ids']!=physical['frame_ticks'] or (a['eventful'] and (a['margin']!=raw['eos_margin'] or a['winner']!=raw['winner_token_id'])):
                                    raise RuntimeError('read observer differs from native raw physical receipt')
                                if b['selected'] is not None:prefix.append(b['selected'])
                            rows.append(rec)
                        if at!=len(observed):raise RuntimeError('unbound free reads')
                        reads[group]=rows
                        if pin()!=p:raise RuntimeError('crossover evaluation changed owner')
                if owner==weights:
                    reference=state['behavior']['pre' if owner=='pre' else 'candidate']['reports']
                    if any(reports[g]['rows']!=reference[g]['rows'] for g in reports):raise RuntimeError('native diagonal raw parity failed')
                restore(owner)
                state['crossover']['cells'][owner+'__'+weights]=dict(owner=owner,W=weights,pins=p,reports=reports,reads=reads,owner_restored=True,seconds=time.monotonic()-before)
                save();print(owner,weights,{g:(r['completed_correct'],r['immediate_eos']) for g,r in reports.items()},flush=True)
    finally:restore('post')
    state['crossover']['post_restored']=True;save()


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6661);a=p.parse_args()
    torch.set_num_threads(1);run(a.seed,a.assets,a.out,fresh_source=True,behavior_canary=True,crossover_callback=crossover)

if __name__=='__main__':main()
