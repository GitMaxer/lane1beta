"""Bounded real-public-GPT2 contrast and old-W retention diagnostic.

Fresh stock native Flat owner; three actual BPE output IDs. Independent
read-only physical teacher capture and real native free generation. Fit
only LocalProjector on eight train cases per arm, no heldout selection; do
not confuse this constrained linear fit with native physiological learning.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from ziwago.cognition.language.local_projector import LocalProjector
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256


MODES = ('native', 'loss_aware', 'consistent')
STRESS = (
    ('short_name', 'The lantern belongs to Ed.', 'The lantern belongs to Jo.'),
    ('negation', 'The lantern is bright.', 'The lantern is not bright.'),
    ('punctuation', 'The lantern is bright.', 'The lantern is bright?'),
    ('fragmented_utf8', 'The lantern is 赤。', 'The lantern is 青。'),
    ('multilingual_lexeme', 'The lantern is синий.', 'The lantern is красный.'),
)


def emit(row):
    print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)


def digest(core):
    return data_sha256(core.export_runtime_state(reuse_tensors=True, versions={}))


def paired(rows):
    by = {r['key']: r for r in rows}
    result = []
    for key, x in by.items():
        part, idx, swap, obj = key.split('-')
        if swap != '0':
            continue
        y = by[f'{part}-{idx}-1-{obj}']
        result.append(dict(group=part, left=key, right=y['key'],
            query_exact=x['query']==y['query'], both_events=x['event'] and y['event'],
            feature_exact=x['feature']==y['feature'] if x['event'] and y['event'] else None,
            query_l2=float(torch.tensor(x['query']).sub(torch.tensor(y['query'])).norm()),
            feature_l2=float(torch.tensor(x['feature']).sub(torch.tensor(y['feature'])).norm())
                           if x['event'] and y['event'] else None))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True)
    p.add_argument('--seed',type=int,default=71)
    p.add_argument('--zones',type=int,default=4,choices=[2,4,8,16])
    p.add_argument('--width',type=int,default=256,choices=[64,128,256,512,1024]);a=p.parse_args()
    torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,
        cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False)
    loop=c.spiking_language_loop; red,blue=(c.encode_text(x)[0] for x in ('red','blue'))
    eos=int(c.eos_token_id);labels=[red,blue,eos];loop.ensure_tokens(labels)
    c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
    c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False
    rows=[]
    for split,panel in [('train',[('lantern','cup'),('stone','leaf')]),
                        ('wrapper',[('lantern','cup')]),('novel',[('kite','drum')])]:
        for i,(x,y) in enumerate(panel):
            for swap in (0,1):
                cols=('red','blue') if not swap else ('blue','red')
                scene=(f'The {x} is {cols[0]} and the {y} is {cols[1]}.' if split=='train' else
                       f'On the table, a {x} is {cols[0]} while a {y} is {cols[1]}.')
                for obj_index,obj in enumerate((x,y)):
                    prompt=scene+(f' Which color is the {obj}?' if split=='train' else f' Name the color of the {obj}.')
                    rows.append(dict(key=f'{split}-{i}-{swap}-{obj_index}',split=split,prompt=prompt,
                                     prompt_ids=c.encode_text(prompt),target=red if cols[obj_index]=='red' else blue))
    assert len({tuple(x['prompt_ids']) for x in rows})==len(rows)
    initial_w=loop.w_projector.detach().clone();initial=digest(c)
    asset_hash={n:hashlib.sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()
                for n in ('vocab.json','merges.txt')}
    emit(dict(stage='start',runtime_source_sha256=runtime_source_sha256(),asset_sha256=asset_hash,
              shape=[a.zones,a.width],seed=a.seed,threads=1,initial=initial,labels=labels,rows=rows))

    def teacher(prompt,key,mode,cache,target=None,acc=None):
        before=c.chemistry.tick
        with c.evaluation_context(external_backup_cache=cache):
            raw=c.compute_stimulus_vec64(c.encode_text(prompt));c.moe_cortex.release_fast_spike_adaptation()
            bindings=c.role_filler_binder.extract_slot_bindings(prompt)
            q,poles,_=c._prepare_language_query(prompt,raw,use_ngrams=False,role_filler_bindings=bindings,
                                                 fast=True,query_preparation_mode=mode)
            c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
            first=None;positions=(target,eos) if target is not None else (None,)
            for i,expected in enumerate(positions):
                ids,scores,out,_=c._language_token_distribution(q,[] if i==0 else [target],i,use_tdr=True)
                assert ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
                event=bool(loop.last_spike_nonzero)
                if acc is not None:assert acc.observe(loop,expected)==event
                if i==0:
                    first=dict(key=key,prompt=prompt,event=event,query=q.tolist(),feature=loop.last_features.tolist(),
                               raw_scores=scores.tolist(),selected=ids[int(scores.argmax())] if event else None,
                               pole_indices=list(c.last_selected_ca3_pole_indices),
                               frame_ticks=[int(f.tick_id) for f in out.zone_event_frames])
            first['ticks']=int(c.chemistry.tick-before)
        assert c.chemistry.tick==before
        return first

    def free(r,mode,cache):
        before=c.chemistry.tick
        with c.evaluation_context(external_backup_cache=cache):
            out=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,
                                                 mesh_recovery_extra_windows=0,query_preparation_mode=mode)
            trace=c.last_token_evidence_trace
            decisions=[x.get('decision',{}) for x in trace]
            ids=[d['selected_token_id'] for d in decisions if d.get('committed') and d.get('selected_token_id') is not None]
            finish=out['generation_finish_reason']
            result=dict(key=r['key'],split=r['split'],target=r['target'],response=out['pure_weight_generated_response'],
                        ids=ids,finish=finish,first_correct=bool(ids and ids[0]==r['target']),
                        exact=ids==[r['target'],eos] and finish=='learned_eos',ticks=int(c.chemistry.tick-before))
        return result

    def aggregate(rs):
        result={}
        for split in ('train','wrapper','novel'):
            vals=[r for r in rs if r['split']==split]
            result[split]=dict(n=len(vals),first=sum(r['first_correct'] for r in vals),exact=sum(r['exact'] for r in vals),
                               finish=dict(collections.Counter(r['finish'] for r in vals)),ticks=sum(r['ticks'] for r in vals))
        return result

    fitted={};captured={};geometry={};free_results={}
    for mode in MODES:
        assert torch.equal(loop.w_projector,initial_w)
        acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu')
        train_capture=[]
        with ExternalEvaluationBackupCache() as cache:
            for r in rows:
                # Fixed split; only train teacher positions may update sufficient statistics.
                train_capture.append(teacher(r['prompt'],r['key'],mode,cache,r['target'],acc if r['split']=='train' else None))
            stress=[]
            for name,left,right in STRESS:
                x=teacher(left,f'{name}/a',mode,cache);y=teacher(right,f'{name}/b',mode,cache)
                stress.append(dict(name=name,left=x,right=y,query_exact=x['query']==y['query'],
                    both_events=x['event'] and y['event'],feature_exact=x['feature']==y['feature'] if x['event'] and y['event'] else None))
        assert digest(c)==initial
        captured[mode]=train_capture; geometry[mode]=paired(train_capture)
        emit(dict(stage='capture',mode=mode,rows=train_capture,pairs=geometry[mode],stress=stress,
                  fit_counts=acc.counts.tolist(),exact_restore=True))
        if all(x>0 for x in acc.counts.tolist()):
            acc.commit(loop);fitted[mode]=loop.w_projector.detach().clone()
        loop.w_projector.copy_(initial_w)
        assert digest(c)==initial
    for fit_mode,w in fitted.items():
        loop.w_projector.copy_(w);anchor=digest(c)
        for eval_mode in (('native','loss_aware') if fit_mode=='native' else (fit_mode,)):
            with ExternalEvaluationBackupCache() as cache:
                values=[free(r,eval_mode,cache) for r in rows]
            assert digest(c)==anchor
            free_results[(fit_mode,eval_mode)]=values
            emit(dict(stage='free',fit_mode=fit_mode,eval_mode=eval_mode,rows=values,aggregate=aggregate(values),exact_restore=True))
        loop.w_projector.copy_(initial_w);assert digest(c)==initial
    ret={}
    if ('native','native') in free_results:
        base={x['key']:x for x in free_results['native','native']}
        cand={x['key']:x for x in free_results['native','loss_aware']}
        for split in ('train','wrapper','novel'):
            got=[x for x in base.values() if x['split']==split and x['exact']]
            ret[split]=dict(original_correct=len(got),retained=sum(cand[x['key']]['exact'] for x in got),
                            lost=[x['key'] for x in got if not cand[x['key']]['exact']])
    emit(dict(stage='summary',fit_modes=list(fitted),geometry={mode:{'query_collisions':sum(x['query_exact'] for x in v),
            'joint_events':sum(x['both_events'] for x in v),'feature_collisions':sum(x['feature_exact'] is True for x in v)}
            for mode,v in geometry.items()},free={f'{a}/{b}':aggregate(v) for (a,b),v in free_results.items()},
            frozen_native_W_retention=ret,exact_source_restored=digest(c)==initial,release_permitted=False,
            limitations='fresh stock 3-output public BPE fixture. Fitted W-only, no native physiology learning/G3. Evaluation-only mode; learned CA3 retention requires separate positive old competence.'))
    c.close()


if __name__=='__main__':main()
