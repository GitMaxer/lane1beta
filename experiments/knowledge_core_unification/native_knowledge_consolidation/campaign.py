"""Prospective native multi-token qualification; train from published Frontier03.3.9.

The legacy phase-bound training scaffold is CONSTANT across main arms;
stock means no new port intervention on the same trained scaffold. A direct
unassisted stock read is reported separately. No target enters the new port.
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from collections import Counter
import time
import numpy as np
import torch

import cohort
import design
import experiment339 as old
import owner
import native
from native import hook, require, vector
from prompts import parse
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout

ARMS=('stock','flat','B','C','CB')
SEEDS=(4547,4561)
EXTRA_WAVES=(13,14,15)
BUDGET=2
GAIN=.1


def source(core,prompt,layout):
    clauses=parse(prompt)
    if len(clauses)!=1 or clauses[0].role not in design.ROLES or clauses[0].place not in design.PLACES:
        return None
    clause=clauses[0]
    # Prospective external literal parser; only visible source facets. This
    # compiler does not know teacher label map, expected continuation or EOS.
    fields=[]
    off=0
    for literal,n in zip((clause.person,clause.role,clause.place),layout.roles):
        v=np.mean([vector(core.get_vec64(t)) for t in core.encode_text(literal)],axis=0)
        fields.append(v[off:off+n]);off+=n
    return HarmonicCode.from_fields(layout,fields)


def w_sha(core):
    x=core.spiking_language_loop.w_projector.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(x).cast('B')).hexdigest()


@contextmanager
def train_port(core,bank,mode,protected=False):
    """Observe actual token step and commit only after the actual W update."""
    init=old.Session.__init__;step=old.Session.step;learn=core.spiking_language_loop.learn
    pending=[];rows=[]
    def i(self,owner_,prompt,*a,**kw):
        init(self,owner_,prompt,*a,**kw)
        self.nkb_source=source(owner_,prompt,bank.layout)
        require(self.binding.source is not None and self.nkb_source is not None,'source not qualified')
    def s(self,owner_,prefix,pos,call):
        require(not pending,'pending native credit')
        with owner_.native_knowledge_session(bank,self.nkb_source,mode=mode,budget=BUDGET,max_gain=GAIN) as session:
            result=step(self,owner_,prefix,pos,call)
        pending.append(session)
        return result
    def l(*a,**kw):
        require(len(pending)==1,'native credit chronology')
        session=pending.pop()
        result=learn(*a,**kw)
        status=session.learn_observed(session.source.fingerprint,protected=protected) if result.get('updated') else 'native_no_update'
        rows.append(dict(source=session.source.fingerprint,mode=mode,status=status,
                         updated=bool(result.get('updated')),native_delta=float(result.get('readout_applied_delta_norm',0.)),
                         local_events=[dict(tick=e.tick,zone=e.zone,spikes=e.spikes,mesh_tags=e.mesh_tags,energy=e.energy)
                                       for a,e in session.events if e.local_delivery],
                         windows=session.windows))
        return result
    with hook(old.Session,'__init__',i),hook(old.Session,'step',s),hook(core.spiking_language_loop,'learn',l):
        yield rows
    require(not pending,'unconsumed native credit')


def measure(core,ids,cache,labels,trial,obs,encode,bank,arm,*,raw_stock=False):
    """Add the new port only after the historical source witness qualifies."""
    h=source(core,trial.prompt,bank.layout);windows=[]
    before=bank.fingerprint();begin=old.Session.begin
    mode='observe' if arm=='stock' else arm
    def wrapped(self,owner_,prefix,pos,call):
        if self.binding.source is None or h is None:return begin(self,owner_,prefix,pos,call)
        with owner_.native_knowledge_session(bank,h,mode=mode,budget=BUDGET,max_gain=GAIN) as p:
            out=begin(self,owner_,prefix,pos,call)
        windows.extend(p.windows)
        return out
    if raw_stock:
        tick=int(core.chemistry.tick)
        with core.evaluation_context(external_backup_cache=cache):
            with core.native_knowledge_session(bank,h,mode='observe',budget=BUDGET,max_gain=GAIN) as p:
                o=core.pure_neural_generate_response(trial.prompt,max_tokens=3,use_ngrams=False,
                    beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,
                    query_preparation_mode='native')
            windows.extend(p.windows)
            r=dict(key=trial.key,prompt=trial.prompt,expected=[labels[x] for x in trial.answer]+[native.EOS],
                   ids=list(o['selected_decoder_decision_token_ids']),output=o['pure_weight_generated_response'],
                   finish=o['generation_finish_reason'],ticks=int(core.chemistry.tick)-tick,paths=[])
        require(int(core.chemistry.tick)==tick,'raw stock clock drift')
    else:
        with hook(old.Session,'begin',wrapped):
            r=old.measure(core,ids,cache,labels,trial,obs,encode,'bound')
    require(bank.fingerprint()==before,'free inference modified HKB')
    r.update(port_windows=windows,hkb_source=None if h is None else h.fingerprint,
             exact=r['ids']==r['expected'] and r['finish']=='learned_eos')
    return r


def pair_summary(rows):
    by={}
    for r in rows:
        if len(r['expected'])<2:continue
        wrapper=r['key'].rsplit('.',1)[-1]
        by.setdefault((r['expected'][0],wrapper),[]).append(r)
    pairs=[]
    for group in by.values():
        if len(group)!=2:continue
        a,b=group
        if a['prompt']==b['prompt'] or a['expected'][1:]==b['expected'][1:]:continue
        x,y=a['port_windows'],b['port_windows']
        ax,bx=(x[1] if len(x)>1 else None),(y[1] if len(y)>1 else None)
        def ph(w,k):return [f[k] for f in w['frames']]
        pairs.append(dict(keys=[a['key'],b['key']],correct_first=all(r['ids'] and r['ids'][0]==r['expected'][0] for r in group),
            both_exact=a['exact'] and b['exact'],different_target_content=(a['expected'][1]!=native.EOS and b['expected'][1]!=native.EOS and a['expected'][1]!=b['expected'][1]),
            different_hkb=a['hkb_source']!=b['hkb_source'],reached_second=bool(ax and bx),
            different_ca3=bool(ax and bx and ax['ca3']!=bx['ca3']),
            different_spikes=bool(ax and bx and ph(ax,'spikes')!=ph(bx,'spikes')),
            different_mesh=bool(ax and bx and ph(ax,'mesh')!=ph(bx,'mesh'))))
    return dict(n=len(pairs),both_exact=sum(p['both_exact'] for p in pairs),correct_first=sum(p['correct_first'] for p in pairs),
                both_non_eos_distinct=sum(p['different_target_content'] for p in pairs),
                both_non_eos_distinct_exact=sum(p['different_target_content'] and p['both_exact'] for p in pairs),
                rows=pairs)


def revised(trial,seed):
    words=cohort.vocabulary(seed);first=trial.answer[0]
    return design.Trial(trial.key,trial.prompt,(first,words[(words.index(first)+1)%len(words)]))


def campaign(assets,seed,arm,flip=0):
    t0=time.monotonic();mode='observe' if arm=='stock' else arm
    with owner.fresh(assets,seed) as (core,ids,labels,axes):
        initial=native.digest(core);initialW=w_sha(core)
        obs=native.observations();encode=axes.__getitem__
        bank=NativeKnowledgeCore(4,Layout(width=256),capacity=16,seed=seed)
        train=[];tstart=int(core.chemistry.tick)
        for wave in range(1,13):
            items=cohort.lessons(seed,wave,flip)
            tick=int(core.chemistry.tick)
            if wave<=6:
                with train_port(core,bank,'observe',protected=True) as rows:
                    old.train(core,items,labels,obs,encode,wave,'bound')
            else:
                rows=[];old.train(core,items,labels,obs,encode,wave,'bound')
            train.append(dict(wave=wave,ticks=int(core.chemistry.tick)-tick,port=rows))
        pretrained_ticks=int(core.chemistry.tick)-tstart
        frozen=native.digest(core);beforeW=w_sha(core);hkb_before=bank.state()
        saved={p.key:p.fingerprint for p in bank.pages if p.protected}
        held=cohort.held(seed,False,flip)
        def panel(trials,arm,raw=False):
            before=native.digest(core)
            with native.ExternalEvaluationBackupCache() as cache:
                rows=[measure(core,ids,cache,labels,t,obs,encode,bank,arm,raw_stock=raw) for t in trials]
            require(native.digest(core)==before,'free panel drift')
            return rows
        qualification=panel(held,'stock')
        pre_pairs=pair_summary(qualification)
        prequalified=(pre_pairs['n']==8 and pre_pairs['both_exact']==8)
        # Main control is fixed legacy binding. Raw unassisted stock separately.
        raw=panel(held,'stock',raw=True) if arm=='stock' else []
        pre=qualification if arm=='stock' else panel(held,arm)
        print('NKB_PROGRESS '+json.dumps(dict(stage='prequalified',seed=seed,arm=arm,qualified=prequalified,
                         exact=sum(r['exact'] for r in qualification),n=len(qualification),pairs=pre_pairs['both_exact'],
                         pages=len(bank.pages),ticks=pretrained_ticks)),flush=True)
        extra=[];extra_begin=int(core.chemistry.tick)
        # Same new continuation task for every arm: B-only known source
        # contexts, distinct second lexical token, no teacher replay of A.
        for wave in EXTRA_WAVES:
            src=[revised(t,seed) for t in cohort.lessons(seed,12,flip)]
            tick=int(core.chemistry.tick)
            with train_port(core,bank,mode,protected=False) as rows:
                old.train(core,src,labels,obs,encode,wave,'bound')
            extra.append(dict(wave=wave,ticks=int(core.chemistry.tick)-tick,port=rows))
        extra_ticks=int(core.chemistry.tick)-extra_begin
        afterW=w_sha(core)
        after_held=[revised(t,seed) if int(t.key[1])//2!=cohort.FIRST[seed] else t for t in held]
        final=panel(after_held,arm)
        protected_ok=all(next((p.fingerprint for p in bank.pages if p.key==k),None)==v for k,v in saved.items())
        require(protected_ok,'unrelated protected page changed')
        native.check_vocab(core,ids)
        hkb_after=bank.state()
        return dict(schema='native_knowledge_consolidation.v1',origin='actual_cpu_flat',seed=seed,arm=arm,flip=flip,
            shape=[4,256],vocabulary=50257,legacy_phase_policy='bound',production_enabled=False,
            initial=initial,initial_W=initialW,pretrained=frozen,pretrained_W=beforeW,trained_W=afterW,
            prequalified=prequalified,pretrained_ticks=pretrained_ticks,extra_training_ticks=extra_ticks,
            training_slots=sum(len(x['port']) for x in extra),pretrain=train,extra=extra,
            hkb_before=hkb_before,hkb_after=hkb_after,protected_page_exact=protected_ok,
            qualification=qualification,raw_stock=raw,pre=pre,final=final,qualification_pairs=pre_pairs,
            pre_pairs=pair_summary(pre),final_pairs=pair_summary(final),elapsed_seconds=time.monotonic()-t0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=campaign(a.assets,a.seed,a.arm)
    a.output.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    print('NKB_DONE '+json.dumps(dict(seed=a.seed,arm=a.arm,qualified=result['prequalified'],
          exact=sum(x['exact'] for x in result['final']),n=len(result['final']),pairs=result['final_pairs']['both_exact'],
          lexical_pairs=result['final_pairs']['both_non_eos_distinct_exact'],extra_ticks=result['extra_training_ticks'])),flush=True)
if __name__=='__main__':main()
