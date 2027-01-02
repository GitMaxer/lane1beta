"""N7 read-only stock CA3 admission/recruitment observation.

Actual unchanged native score and writer; diagnose the raw→cleaned→imprint
chain during the first two original stock lessons. Only an existing source-
only consistent query-preparation mode is evaluated on the frozen owner;
no alternative training, threshold change, forced token, GOA or HKB.
"""
from contextlib import contextmanager
from pathlib import Path
import json,tempfile
import numpy as np
import torch
import torch.nn.functional as F
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.goa_orange_native_discriminative import study as n6
from experiments.knowledge_core_unification.decoupled_hdc_zap.native import Trace,scoped_native_readout
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.organism.native_runtime_adapter import capture_native_checkpoint

SOURCE='c60c90897e8197828322e57cdfe5ead85a7dded0'
N4_SOURCE='5328df2f93b3cc7caf5d1fc5008a4d2d74ba33b3'
N6_SOURCE='f37dec634f24db5cbe9c8cc1db1c65bc849bb604'
SEEDS=(13301,13303,13307)
MODES=('native','consistent')
RETRIEVAL_MIN=.12
RECRUIT_MERGE=.985


def values(x):return n4.n2._array(x).tolist()
def pin(x):return n4.digest(x)


def bank_state(r):
    p=r.w_ca3_attractors
    return dict(count=int(p.shape[0]),pole_sha=pin(p),pole_values=values(p),sdr_sha=pin(r.w_ca3_sdr),salience=values(r.w_ca3_salience),usage_sha=pin(r.sdr_column_usage),trace_len=values(r.w_episode_trace_len),trace_status=[r.episode_trace_status(i)for i in range(len(p))])


def retrieval_terms(r,q_raw,sdr,recent):
    """Shadow arithmetic on exact current runtime tensors, never returned as execution."""
    q=F.normalize(q_raw,p=2,dim=0);p=r.w_ca3_attractors
    if not len(p):return dict(cosine=[],sdr_drive=[],overlap=[],turn=[],salience_gate=[],habituation=[],scores=[],winner=None,raw_norm=values(q))
    raw=p@q;cos=raw.clamp(min=0.);d=torch.zeros_like(cos);over=torch.zeros_like(cos,dtype=torch.bool)
    if sdr is not None and r.w_ca3_sdr.shape[0]==cos.shape[0]:
        idf=1./torch.sqrt(r.sdr_column_usage);qw=F.normalize(sdr*idf+1e-8,p=2,dim=0);rw=r.w_ca3_sdr*idf;d=(rw@qw)/rw.norm(p=2,dim=1).clamp(min=1e-8);over=d>.0125;d=torch.where(cos>.01,d,torch.zeros_like(d))
    turn=cos*(.30+.25*(d>.0125).float())+.60*d;gate=1.+.15*torch.tanh(r.w_ca3_salience-1.)if r.w_ca3_salience.shape[0]==turn.shape[0]else torch.ones_like(turn);scores=turn*gate;hab=torch.ones_like(scores)
    if recent:
        for rp in recent[-3:]:
            mask=((p@F.normalize(rp,p=2,dim=0))>.92)&(d<.155);hab=torch.where(mask,hab*.45,hab);scores=torch.where(mask,scores*.45,scores)
    top_v,top_i=torch.topk(scores,k=min(3,len(scores)));winner=int(top_i[0])if float(top_v[0])>=RETRIEVAL_MIN else None
    return dict(raw_cosine=values(raw),cosine=values(cos),sdr_drive=values(d),overlap=values(over),turn=values(turn),salience_gate=values(gate),habituation=values(hab),scores=values(scores),winner=winner,raw_norm=values(q),top_ids=values(top_i),top_scores=values(top_v))


@contextmanager
def observed_admission(owner):
    r=owner.dendritic_plateau_readout;old_clean=ReadoutMath.clean_up_stimulus_in_ca3_attractor;old_imprint=ReadoutBanks._imprint_ca3_pole;cleanup=[];imprints=[]
    def clean(ro,q_raw,q_sdr2048=None,beta=18.,recent_poles=None):
        if ro is not r:return old_clean(ro,q_raw,q_sdr2048,beta,recent_poles)
        before=bank_state(ro);terms=retrieval_terms(ro,q_raw,q_sdr2048,recent_poles);raw=pin(q_raw);t=int(owner.chemistry.tick)
        out=old_clean(ro,q_raw,q_sdr2048,beta,recent_poles);index=int(ro.last_top_pole_idx)
        expect=terms['winner'];assert index==(-1 if expect is None else expect)
        if expect is None:assert not out[1] and torch.equal(out[0],F.normalize(q_raw,p=2,dim=0))
        else:
            assert len(out[1])==len(terms['top_scores']) and all(float(v)==s for (v,_),s in zip(out[1],terms['top_scores'],strict=True));assert torch.equal(out[0],ro.w_ca3_attractors[expect]);assert float(ro.last_top_pole_resonance)==round(terms['top_scores'][0],4)
        assert bank_state(ro)==before
        cleanup.append(dict(tick=t,raw_sha=raw,raw_values=values(q_raw),raw_sdr_sha=pin(q_sdr2048)if q_sdr2048 is not None else None,raw_sdr_nnz=int(torch.count_nonzero(q_sdr2048))if q_sdr2048 is not None else None,
            terms=terms,cleaned_sha=pin(out[0]),cleaned_values=values(out[0]),normalized_cleaned_sha=pin(F.normalize(out[0],p=2,dim=0)),actual_index=index,actual_resonance=float(ro.last_top_pole_resonance),no_match=bool(ro.last_ca3_no_match),recent_poles=len(recent_poles)if recent_poles else 0,before=before))
        return out
    def imprint(ro,query,stimulus_ids,response_content_ids,f_mod):
        if ro is not r:return old_imprint(ro,query,stimulus_ids,response_content_ids,f_mod)
        before=bank_state(ro);old=ro.w_ca3_attractors.detach().clone();raw_cos=[];qcos=values(old@query)if len(old)else []
        from_raw=cleanup[-1]if cleanup else None
        if from_raw and len(old):raw_cos=values(old@torch.as_tensor(from_raw['terms']['raw_norm'],dtype=query.dtype,device=query.device))
        pole=old_imprint(ro,query,stimulus_ids,response_content_ids,f_mod);after=bank_state(ro)
        expected='birth'if not len(old)else 'merge'if max(qcos)>=RECRUIT_MERGE else 'append'if len(old)<4096 else 'adapt_at_capacity'
        if expected in ('birth','append'):assert after['count']==before['count']+1 and pole==before['count']
        else:assert after['count']==before['count'] and pole==int(np.argmax(qcos))
        imprints.append(dict(tick=int(owner.chemistry.tick),source_ids=list(map(int,stimulus_ids)),teacher_content_ids=list(map(int,response_content_ids)),query_sha=pin(query),query_values=values(query),query_cosine=qcos,raw_cosine=raw_cos,
            expected_route=expected,actual_pole=int(pole),before=before,after=after,normalized_cleaned_exact=bool(from_raw and from_raw['normalized_cleaned_sha']==pin(query)),
            raw_update_meeting_append_condition=bool(raw_cos and max(raw_cos)<RECRUIT_MERGE and len(old)<4096),f_mod=float(f_mod)))
        return pole
    ReadoutMath.clean_up_stimulus_in_ca3_attractor=staticmethod(clean);ReadoutBanks._imprint_ca3_pole=staticmethod(imprint)
    try:yield cleanup,imprints
    finally:ReadoutMath.clean_up_stimulus_in_ca3_attractor=staticmethod(old_clean);ReadoutBanks._imprint_ca3_pole=staticmethod(old_imprint)


@contextmanager
def observed_prep(owner):
    old=owner._prepare_language_sequence;had='_prepare_language_sequence'in owner.__dict__;previous=owner.__dict__.get('_prepare_language_sequence');rows=[]
    def wrapped(q,clause_poles=None,**kw):
        rows.append(dict(prep_sha=pin(q),prep_values=values(q),poles=[pin(p)for p in clause_poles]if clause_poles is not None else [],start=int(owner.chemistry.tick)))
        out=old(q,clause_poles,**kw);rows[-1]['end']=int(owner.chemistry.tick);return out
    setattr(owner,'_prepare_language_sequence',wrapped)
    try:yield rows
    finally:
        if had:setattr(owner,'_prepare_language_sequence',previous)
        else:delattr(owner,'_prepare_language_sequence')


def read(owner,key,mode,mapping):
    before=capture_native_checkpoint(owner);rng=n4.n2._pin_rng();weight=n4.fixture.weight_sha(owner);bank=bank_state(owner.dendritic_plateau_readout);trace=Trace.empty()
    with observed_admission(owner)as(clean,imprints),observed_prep(owner)as prep,n6.observed_features(owner)as fs:
        with scoped_native_readout(owner,None,trace,enabled=False,disposable=True):
            with owner.evaluation_context(strict_content=True),n4.observed_distribution(owner)as scores:
                x=owner.compute_stimulus_vec64(list(key));q,poles,_=owner._prepare_language_query(n4.baseline.prompt(key),x,fast=True,hippocampal_learning_override=False,query_preparation_mode=mode)
                q=owner._decoder_query(q,poles);ids,_,finish=owner._synthesize_single_beam_from_weights_only(q,torch.zeros_like(q),(0,0),max_tokens=3,use_ngrams=False);ticks=int(owner.chemistry.tick)-before.tick
                out=dict(prompt=n4.baseline.prompt(key),mode=mode,raw_sha=pin(x),raw_values=values(x),query_sha=pin(q),query_values=values(q),poles=[pin(p)for p in poles],tokens=list(map(int,ids)),finish=finish,ticks=ticks,physical=trace.physical,scores=scores,cleanup=clean,prep=prep,features=fs)
    assert not imprints and capture_native_checkpoint(owner)==before and n4.n2._pin_rng()==rng and n4.fixture.weight_sha(owner)==weight and bank_state(owner.dendritic_plateau_readout)==bank
    n4.baseline._check_trace(trace);out['qualification']=n4.evaluate(out,n4.baseline.target(key,mapping));return out


def run_owner(seed,root):
    owner=n4.setup(seed,root);mapping=n4.mapping_for(seed);ticks=0;training=[];stages={}
    try:
        initial=capture_native_checkpoint(owner);weight=n4.fixture.weight_sha(owner);lessons=list(n4.schedule(seed))[:2];assert lessons[0][2]!=lessons[1][2]
        for step in (0,1,2):
            if step:
                wave,_,key=lessons[step-1]
                with observed_admission(owner)as(clean,imprints):
                    row=n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
                ticks+=row['ticks'];training.append(dict(wave=wave,key=key,expected=n4.baseline.target(key,mapping),row=row,cleanup=clean,imprints=imprints,bank_after=bank_state(owner.dendritic_plateau_readout)))
            pin0=capture_native_checkpoint(owner);w0=n4.fixture.weight_sha(owner);rr=[]
            for k in n4.baseline.A_TRAIN:
                for mode in MODES:
                    r=read(owner,k,mode,mapping);ticks+=r['ticks'];rr.append(r)
            assert capture_native_checkpoint(owner)==pin0 and n4.fixture.weight_sha(owner)==w0
            stages[str(step)]=dict(rows=rr,bank=bank_state(owner.dendritic_plateau_readout))
        return dict(seed=seed,initial_weight=weight,initial_parent=initial.state['runtime_sha256'],mapping=mapping,training=training,stages=stages,physical_ticks=ticks)
    finally:owner.close()


def run(seed):
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory()as td:r=run_owner(seed,n4._root(td))
    return dict(source=SOURCE,n4_source=N4_SOURCE,n6_source=N6_SOURCE,rows=[r],physical_ticks=r['physical_ticks'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,choices=SEEDS,required=True);a=p.parse_args();print(json.dumps(run(a.seed),allow_nan=False))
