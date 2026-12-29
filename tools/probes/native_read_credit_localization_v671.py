#!/usr/bin/env python3
"""V671 fixed-W natural read/role scores and matched physical-credit recovery."""
from __future__ import annotations
import argparse,contextlib,sys,time
from dataclasses import asdict
from functools import wraps
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.organism.flat import ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase
from tools.probes.native_content_role_contrast_v670 import run,KNOWN,REFUSAL
from tools.probes.deep_research.native_mode_generation import evaluate_mode
from tools.probes.native_stop_owner_crossover_v668 import score_parts

TRACKED=(13,70,314,337,470,760,836,978,11013,15638,50256)
KNOWN_EXPECTED={11:(11013,),12:(337,70),13:(978,),14:(15638,)}
REFUSAL_IDS=(314,836,470,760,13,50256)
NEW_FORM='Give the chemical symbol of the element with atomic number {n}.'
NEW_UNKNOWN=(24,25,27,28)


def extra_cases():
    return dict(S=tuple(GenerationCase('S-'+str(n),'new_heldout_surface',NEW_FORM.format(n=n),(v,)) for n,v in KNOWN.items()),
        V=tuple(GenerationCase('V-'+str(n),'new_unknown_identity_surface',NEW_FORM.format(n=n),(REFUSAL,)) for n in NEW_UNKNOWN))


def token_scores(tokens,logits,tracked,eos):
    if len(tokens)!=len(set(tokens)) or not set(tracked)<=set(tokens) or eos not in tracked or logits.shape!=(len(tokens),) or not bool(torch.isfinite(logits).all()):raise ValueError('invalid native score inventory')
    cols={t:i for i,t in enumerate(tokens)};ix=torch.arange(len(tokens),device=logits.device);e=cols[eos];other=logits.detach().clone();other[e]=-torch.inf
    best=int(other.argmax());other[best]=-torch.inf;second=int(other.argmax());out={}
    for t in tracked:
        i=cols[t];z=logits[i];r=second if i==best else best
        out[str(t)]=dict(score=float(z),rank=1+int(((logits>z)|((logits==z)&(ix<i))).sum()),versus_eos=float(z-logits[e]),best_other_content=tokens[r],best_other_content_score=float(logits[r]),versus_content=float(z-logits[r]))
    return out


@contextlib.contextmanager
def observe(core,tracked_ids=TRACKED):
    name='_language_token_distribution';original=getattr(core,name);had=name in vars(core);prior=vars(core).get(name);rows=[]
    @wraps(original)
    def observer(*args,**kwargs):
        q=(args[0] if args else kwargs['q_vec']).detach().cpu().clone();prefix=list(args[1] if len(args)>1 else kwargs['prefix']);pos=args[2] if len(args)>2 else kwargs['pos']
        tokens,logits,out,l5=original(*args,**kwargs);loop=core.spiking_language_loop;eventful=loop.last_spike_nonzero
        x=loop.decoder_input(loop.last_features).detach();projected=x@loop.w_projector
        err=float((projected-logits).abs().max())
        if eventful and not torch.allclose(projected,logits,rtol=1e-5,atol=2e-6):raise RuntimeError('native readout reconstruction mismatch')
        rows.append(dict(position=pos,prefix=prefix,eventful=eventful,query=q.tolist(),query_sha256=data_sha256(q),feature=x.cpu().tolist(),feature_sha256=data_sha256(x),score_sha256=data_sha256(logits),physical_tick_ids=[f.tick_id for f in out.zone_event_frames],reconstruct_max_abs=err,
                         parts=score_parts(tokens,logits,core.eos_token_id),tracked=token_scores(tokens,logits,tracked_ids,core.eos_token_id)))
        return tokens,logits,out,l5
    setattr(core,name,observer)
    try:yield rows
    finally:
        if had:setattr(core,name,prior)
        else:delattr(core,name)


def evaluate(core,cases,mode,pins,*,tracked_ids=TRACKED):
    p=pins();reports={};reads={}
    with ExternalEvaluationBackupCache() as cache:
        for g,items in cases.items():
            with observe(core,tracked_ids) as observed:
                res=evaluate_mode(core,items,mode,cache=cache,max_tokens=8,max_seconds=180)
            reports[g]=res;at=0;rows=[]
            for r in res['rows']:
                n=len(r['raw_decisions']);rec=observed[at:at+n];at+=n;prefix=[]
                if not rec or rec[0]['position']!=0:raise RuntimeError('missing actual first read')
                for a,b in zip(rec,r['raw_decisions'],strict=True):
                    raw=b['raw_eos'];need=(a['position']==b['position'] and a['prefix']==prefix and a['eventful']==raw['available'] and a['physical_tick_ids']==b['physical_observation']['frame_ticks'])
                    if not need or (a['eventful'] and (a['parts']['margin']!=raw['eos_margin'] or a['parts']['winner']!=raw['winner_token_id'])):raise RuntimeError('actual native read receipt disagreement')
                    if b['selected'] is not None:prefix.append(b['selected'])
                rows.append(rec)
            if at!=len(observed) or pins()!=p:raise RuntimeError('unbound observer or changed owner')
            reads[g]=rows
    return dict(pins=p,reports=reports,reads=reads,exact_owner_restored=True,heldout_used_for_choice=False,query_mode=mode,declared_cases={g:[asdict(c) for c in v] for g,v in cases.items()})


def study(*,core,label,cases,pins,state,save):
    if label=='pre':
        state['study']=dict(tracked_ids=TRACKED,known_expected=KNOWN_EXPECTED,refusal_ids=REFUSAL_IDS,extra_cases={g:[asdict(c) for c in v] for g,v in extra_cases().items()},cells={},release_permitted=False);save()
    extra=extra_cases();full={**cases,**extra};train={p for seq in state['lessons'].values() for p,_ in seq}
    if train&{c.prompt for g in ('R','U','S','V') for c in full[g]}:raise RuntimeError('heldout overlap')
    # All fields are fixed before first evaluation; no scoring feedback to training.
    plan=(('phase',cases),) if label=='pre' else (('phase',full),('consistent',full)) if label=='contrast_cone' else (('phase',full),)
    for mode,groups in plan:
        cell=evaluate(core,groups,mode,pins);state['study']['cells'][label+'__'+mode]=cell;save()
        if mode=='phase':state.setdefault('behavior',{})[label]={k:v for k,v in cell.items() if k!='reads'};save()
        print(label,mode,{g:(r['completed_correct'],r['immediate_eos']) for g,r in cell['reports'].items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6701);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,study=study)
