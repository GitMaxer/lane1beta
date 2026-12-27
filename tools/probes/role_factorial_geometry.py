"""Frozen native role-representation factorial: no fitting, no answer injection.

Fresh real public GPT-2 BPE Flat, stock W; explicit train labels below only
orient offline contrasts. Every observation is a real native first query and
first Mesh/SLL decoder distribution, with exact rollback. No physical learning,
row reindexing, or live loss-aware hook: the latter is a temporary method bound
only inside evaluation on a verified fresh empty CA3 bank.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
import hashlib
import inspect
import itertools
import json
from pathlib import Path
import random
import resource
import textwrap
import types

import numpy as np
import torch

from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256, runtime_source_sha256

MODES=('native','loss_aware','consistent','addressed','angle_control')
PINNED_FALLBACK_SHA256='cdb85a739ec642338e11862a1546c1bff48a18b8f2da16bc9f88284d0e646709'
FAMILIES=(
    ('train','A','lantern','cup',0), ('train','B','stone','leaf',0), ('train','C','bell','boat',0),
    ('holdout','D','book','chair',1), ('holdout','E','drum','kite',2),
    # Deliberately hybrid lexical stress (English color labels, UTF-8 fragments), not language translation.
    ('holdout','F','лампа','чашка',0),
)


def scene(x,y,colors,style,reverse=False):
    a,b=(y,x) if reverse else (x,y);u,v=colors[::-1] if reverse else colors
    if style==0:return f'The {a} is {u} and the {b} is {v}.'
    if style==1:return f'On the table, a {a} is {u} while a {b} is {v}.'
    return f'The {a} appears {u}; the {b} appears {v}.'


def question(x,style):
    return (f' Which color is the {x}?' if style==0 else f' Name the color of the {x}.' if style==1
            else f' State the color of the {x}.')


def panel():
    rows=[]
    for split,name,x,y,style in FAMILIES:
        for assignment in (0,1):
            colors=('red','blue') if not assignment else ('blue','red')
            for ask,obj in enumerate((x,y)):
                rows.append(dict(key=f'{name}{assignment}{ask}',family=name,split=split,kind='factorial',
                    assignment=assignment,ask=ask,target=colors[ask],prompt=scene(x,y,colors,style)+question(obj,style)))
        rows.append(dict(key=f'{name}-reorder',family=name,split=split,kind='reorder',
            target='red',prompt=scene(x,y,('red','blue'),style,reverse=True)+question(x,style)))
    # Same literal question with opposite labels is intentionally unanswerable.
    # Prevent any diagnostic from confusing distinct labels with distinct input.
    for i,lab in enumerate(('red','blue')):
        rows.append(dict(key=f'empty-{i}',family='none',split='control',kind='question_only',
                         target=lab,prompt='Which color is the lantern?'))
    return rows


def exact_source_loss_aware_method():
    cls=ZiwagoPureSynapticDialogueOrganismV14
    method=cls.compute_clause_attractor_poles
    source=textwrap.dedent(inspect.getsource(method))
    # This is the verified fresh-bank case of research/ca3...@d01bb14.
    # Fail on future source drift rather than silently transplant stale code.
    if hashlib.sha256(source.encode()).hexdigest()!=PINNED_FALLBACK_SHA256:
        raise ValueError('Unverified CA3 fallback source; re-audit before running')
    old='self.compute_stimulus_vec64(c_ids),'
    if source.count(old)!=1:raise ValueError('Unmatched fallback hook')
    ns=dict(method.__globals__)
    exec(compile(source.replace(old,'self.compute_stimulus_vec64(u_ids),'),'<disposable-fresh-loss-aware>','exec'),ns)
    return ns[method.__name__]


@contextmanager
def fresh_loss_aware_scope(core,method):
    if (int(getattr(core,'_evaluation_depth',0))<=0 or core.learning_enabled is not False
            or core.dendritic_plateau_readout.w_ca3_attractors.shape[0]!=0
            or 'compute_clause_attractor_poles' in vars(core)):
        raise ValueError('loss-aware measurement requires fresh empty-bank read-only owner')
    core.compute_clause_attractor_poles=types.MethodType(method,core)
    try:yield
    finally:del core.compute_clause_attractor_poles


def vec(x):
    return np.asarray(x,dtype=np.float64).reshape(-1)


def unit(x):
    length=float(np.linalg.norm(x));return x/length if length>1e-12 else None


def cosine(a,b):
    u,v=unit(a),unit(b);return None if u is None or v is None else float(np.clip(u@v,-1,1))


def rank_report(matrix):
    if len(matrix)==0:return dict(n=0,rank=0,effective_rank=0.,singular_values=[])
    s=np.linalg.svd(np.stack(matrix),compute_uv=False)
    rank=int((s>max(1e-12,float(s.max())*1e-6)).sum())
    mass=s*s;prob=mass[mass>0]/mass.sum() if mass.sum()>0 else np.empty(0)
    return dict(n=len(matrix),rank=rank,effective_rank=float(np.exp(-(prob*np.log(prob)).sum())) if len(prob) else 0.,
                singular_values=s.tolist())


def oriented_pairs(table,field):
    # Both edge types orient red minus blue. Assignment edge toggles the
    # scene while the same question remains; query edge toggles only the ask.
    out=[]
    for kind,edges in [('assignment',(((0,0),(1,0)),((0,1),(1,1)))),
                       ('query',(((0,0),(0,1)),((1,0),(1,1))))]:
        for u,v in edges:
            x,y=table[u],table[v]
            assert x['target']!=y['target']
            if x['target']=='blue':x,y=y,x
            both=x['event'] and y['event']
            a,b=vec(x[field]),vec(y[field]);d=a-b
            # No feature direction may be claimed when either distribution is eventless.
            valid=both or field in ('raw','query')
            if not valid:d=None
            out.append(dict(kind=kind,red=x['key'],blue=y['key'],event=both,
                exact=bool(np.array_equal(a,b)) if valid else None,
                l2=float(np.linalg.norm(d)) if valid else None,
                cosine=cosine(a,b) if valid else None,direction=d))
    return out


def reference(directions):
    values=[unit(v) for v in directions];values=[v for v in values if v is not None]
    return unit(np.sum(values,axis=0)) if len(values) else None


def score_direction(pairs,ref):
    values=[]
    for p in pairs:
        d=p['direction'];u=unit(d) if d is not None else None
        values.append(dict(kind=p['kind'],red=p['red'],blue=p['blue'],
            signed_cosine=float(np.clip(ref@u,-1,1)) if ref is not None and u is not None else None))
    return values


def analyze_geometry(rows,field):
    families={};reorder={};question_only=[]
    for r in rows:
        if r['kind']=='factorial':families.setdefault(r['family'],{})[(r['assignment'],r['ask'])]=r
        elif r['kind']=='reorder':reorder[r['family']]=r
        elif r['kind']=='question_only':question_only.append(r)
    per={};all_pairs=[];within=[];directions={};controls=[]
    for name,table in families.items():
        assert len(table)==4 and set(table)==set(itertools.product((0,1),(0,1)))
        ps=oriented_pairs(table,field);all_pairs.extend(ps)
        complete=all(r['event'] for r in table.values()) or field in ('raw','query')
        x={k:vec(v[field]) for k,v in table.items()}
        if complete:
            # Four-cell interaction, removing additive assignment/question terms.
            d=(x[0,0]+x[1,1]-x[0,1]-x[1,0])/2
            directions[name]=d
            mean=sum(x.values())/4;within.extend(v-mean for v in x.values())
        else:d=None
        b=table[0,0];c=reorder.get(name);a01=next(p for p in ps if p['kind']=='assignment' and p['red']==b['key'])
        if c is not None:
            valid=(b['event'] and c['event']) or field in ('raw','query')
            nuisance=float(np.linalg.norm(vec(b[field])-vec(c[field]))) if valid else None
            controls.append(dict(family=name,split=b['split'],reorder_same_target_l2=nuisance,
                 assignment_l2=a01['l2'],ratio=nuisance/a01['l2'] if nuisance is not None and a01['l2'] is not None and a01['l2']>1e-12 else None))
        per[name]=dict(split=b['split'],complete=complete,interaction_l2=float(np.linalg.norm(d)) if d is not None else None,
                       pairs=ps)
    train=[name for name,record in per.items() if record['split']=='train' and name in directions]
    heldout=[];trainloo=[]
    for name,record in per.items():
        ref=reference([directions[t] for t in train if t!=name])
        scored=score_direction(record['pairs'],ref)
        record['diagnostic_projection']=scored
        (trainloo if record['split']=='train' else heldout).extend(scored)
    def counts(values):
        vals=[x['signed_cosine'] for x in values if x['signed_cosine'] is not None]
        return dict(total=len(values),available=len(vals),positive=sum(x>1e-12 for x in vals),negative=sum(x< -1e-12 for x in vals),
                    mean=float(np.mean(vals)) if vals else None)
    # Exact train-family sign randomization, not a population statistical claim.
    null=[]
    for signs in itertools.product((-1.,1.),repeat=len(train)):
        ref=reference([directions[t]*sign for t,sign in zip(train,signs)])
        nv=[]
        for name,record in per.items():
            if record['split']=='holdout':nv.extend(score_direction(record['pairs'],ref))
        null.append(counts(nv)['positive'])
    pair_summary={}
    for kind in ('assignment','query'):
        ps=[x for x in all_pairs if x['kind']==kind]
        pair_summary[kind]=dict(total=len(ps),joint_events=sum(x['event'] for x in ps),exact=sum(x['exact'] is True for x in ps),
             median_l2=float(np.median([x['l2'] for x in ps if x['l2'] is not None])) if any(x['l2'] is not None for x in ps) else None)
    neg=None
    if len(question_only)==2:
        a,b=question_only;assert a['prompt']==b['prompt'] and a['target']!=b['target']
        neg=dict(both_eventful=a['event'] and b['event'],exact=a[field]==b[field])
    for record in per.values():
        for p in record['pairs']:p.pop('direction')
    return dict(pair_summary=pair_summary,per_family=per,within_family_feature_rank=rank_report(within),
        interaction_rank=rank_report(list(directions.values())),
        interaction_alignment=[dict(a=a,b=b,cosine=cosine(directions[a],directions[b])) for a,b in itertools.combinations(directions,2)],
        train_leave_family_out=counts(trainloo),holdout_against_train=counts(heldout),
        holdout_by_kind={k:counts([v for v in heldout if v['kind']==k]) for k in ('assignment','query')},
        holdout_sign_null_positive_counts=null,reorder_controls=controls,identical_question_control=neg)


def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def cap_rss():
    peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    if peak>1536:raise RuntimeError('RSS budget exceeded')
    return peak


def main():
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,default=71)
    p.add_argument('--shape',choices=('2x128','4x256'),default='2x128');a=p.parse_args()
    Z,N=map(int,a.shape.split('x'));torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    method=exact_source_loss_aware_method()
    c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,
        cortical_shape=(Z,N),speech_representation='coincidence',collect_telemetry=False)
    loop=c.spiking_language_loop;red,blue=(c.encode_text(x)[0] for x in ('red','blue'));labels=[red,blue,int(c.eos_token_id)]
    assert len(set(labels))==3 and c.encode_text('red')==[red] and c.encode_text('blue')==[blue]
    loop.ensure_tokens(labels);c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False
    c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False
    rows=panel();fixed={r['key']:r for r in rows}
    for r in rows:r['ids']=c.encode_text(r['prompt'])
    for _,fam,*_ in FAMILIES:
        for ask in (0,1):
            a0,a1=fixed[f'{fam}0{ask}'],fixed[f'{fam}1{ask}']
            assert Counter(a0['ids'])==Counter(a1['ids']) and a0['ids']!=a1['ids']
    initial=digest(c);ws=data_sha256(loop.w_projector)
    emit(dict(stage='start',runtime_source_sha256=runtime_source_sha256(),asset_sha={n:hashlib.sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest() for n in ('vocab.json','merges.txt')},
              seed=a.seed,shape=[Z,N],threads=1,labels=labels,initial_state_sha=initial,initial_W_sha=ws,panel=rows,peak_rss_mib=cap_rss()))
    all_modes={};actual={}
    for mode in MODES:
        receipts=[]
        with ExternalEvaluationBackupCache() as cache:
            for r in rows:
                before=int(c.chemistry.tick)
                with c.evaluation_context(external_backup_cache=cache):
                    raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation()
                    binds=c.role_filler_binder.extract_slot_bindings(r['prompt'])
                    scope=fresh_loss_aware_scope(c,method) if mode=='loss_aware' else nullcontext()
                    # Observe the actual native preparation call arguments;
                    # the non-language MoE prep output need not publish a
                    # presented_input receipt. No synthetic inference here.
                    prep=[];original_prep=c._prepare_language_sequence
                    def observe_prep(q_vec,clause_poles=None,**options):
                        prep.append(q_vec.detach().clone())
                        return original_prep(q_vec,clause_poles,**options)
                    from unittest.mock import patch
                    with scope, patch.object(c,'_prepare_language_sequence',side_effect=observe_prep):
                        q,poles,first=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=binds,fast=True,
                                                query_preparation_mode='native' if mode=='loss_aware' else mode)
                    assert len(prep)==1
                    c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
                    ids,scores,out,_=c._language_token_distribution(q,[],0,use_tdr=True)
                    assert ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
                    f=loop.last_features.detach().clone();read=loop.decoder_input(f)
                    assert torch.equal((read.to(loop.w_projector)@loop.w_projector).to(f),scores)
                    event=bool(loop.last_spike_nonzero);target=red if r['target']=='red' else blue
                    idx=ids.index(target);rank=1+int((scores>scores[idx]).sum())+int((scores[:idx]==scores[idx]).sum()) if event else None
                    receipts.append(dict(**r,raw=raw.tolist(),query=q.tolist(),prep=prep[0].tolist(),
                      presented=out.presented_input.tolist(),feature=f.tolist(),decoder_input=read.tolist(),scores=scores.tolist(),
                      event=event,raw_rank=rank,raw_margin=float(scores[idx]-scores[1-idx]) if event else None,
                      raw_argmax=ids[int(scores.argmax())] if event else None,ca3_pole_indices=list(c.last_selected_ca3_pole_indices),
                      cue_support=getattr(c,'last_cue_support',None) if mode=='addressed' else None,
                      frame_ticks=[int(x.tick_id) for x in out.zone_event_frames],ticks=int(c.chemistry.tick)-before))
                assert int(c.chemistry.tick)==before and data_sha256(loop.w_projector)==ws
                cap_rss()
        assert digest(c)==initial
        actual[mode]=receipts
        report={field:analyze_geometry(receipts,field) for field in ('raw','query','prep','presented','decoder_input')}
        all_modes[mode]=report
        emit(dict(stage='mode',mode=mode,receipts=receipts,geometry=report,exact_restore=True,peak_rss_mib=cap_rss()))
    cmp=lambda x,y:all(a['query']==b['query'] and a['decoder_input']==b['decoder_input'] and a['event']==b['event'] for a,b in zip(actual[x],actual[y],strict=True))
    emit(dict(stage='summary',addressed_consistent_exact=cmp('addressed','consistent'),
              addressed_all_unindexed=all(r['cue_support'] and r['cue_support'].get('route')=='unindexed' for r in actual['addressed']),
              mode_metrics={m:{k:all_modes[m]['decoder_input'][k] for k in ('pair_summary','train_leave_family_out','holdout_against_train','holdout_by_kind','holdout_sign_null_positive_counts','reorder_controls','identical_question_control')} for m in MODES},
              exact_source_restored=digest(c)==initial,peak_rss_mib=cap_rss(),release_permitted=False,
              limitations='fresh stock 3-token decoder; no W or physiology fitting, label-oriented geometry is diagnostic only; addressed fresh unindexed; no full-vocabulary/G3 or language/retention claims'))
    c.close()


if __name__=='__main__':main()
