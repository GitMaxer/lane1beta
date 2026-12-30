"""Additional receipt consistency checks for Orange 09B/10P/10G a7dd7c73.

This does not reconstruct scores or native physical state from digests. The
historical verifier remains unchanged. This module checks supplied receipt
relationships, fixed schedules, and recomputes strict summary counters.
"""
from __future__ import annotations
import math
from verify_phase_acquisition import check as historical_phase, feature_sha32
from verify_relation_acquisition import verify as historical_relation, check_lesson, need
EOS=50256

def digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)

def token(value):
    return type(value) is int and 0<=value<=EOS

def frame(m):
    ticks=m['frame_ticks']
    need(type(m['physical_ticks']) is int and isinstance(ticks,list) and len(ticks)==m['physical_ticks'] and bool(ticks),'nonempty native physical frame count')
    need(all(type(t) is int and t>=0 for t in ticks) and ticks==list(range(ticks[0],ticks[-1]+1)),'contiguous physical frame chronology')
    need(m['vocab_count']==50257 and all(digest(m[k])for k in ('feature_sha','scores_sha','input_sha')),'typed full-vocabulary digest receipt')
    need(type(m['eventful']) is bool,'explicit physical event status')
    return ticks

def verify_free(rows,expected_sources):
    need(set(rows)==set(expected_sources) and len(expected_sources)==len(set(expected_sources)),'exact free source inventory')
    counts={}
    for sid,v in rows.items():
        ids=v['expected_ids']
        need(isinstance(ids,list) and len(ids)>=2 and ids[-1]==EOS and EOS not in ids[:-1] and all(token(t)for t in ids),'expected explicit content and terminal EOS')
        need(len(v['rows'])==len(v['mesh']) and bool(v['rows']),'actual free physical rows')
        committed=[];previous=-1;observed=0
        for i,(r,m) in enumerate(zip(v['rows'],v['mesh'])):
            ticks=frame(m);need(ticks[0]>previous,'strict free physical chronology');previous=ticks[-1];observed+=len(ticks)
            need(r['position']==m['position']==i and r['frame_ticks']==ticks and r['eventful'] is m['eventful'] and r['feature_sha']==m['feature_sha'] and r['scores_sha']==m['scores_sha'],'joined physical score/read/position mismatch')
            need(r['prefix']==committed and token(r['winner']),'actual committed prefix/winner mismatch')
            expected=ids[i] if i<len(ids) and committed==ids[:i] else None
            need(r.get('target')==expected,'recorded target not tied to expected IDs/prefix')
            if 'feature' in r:need(feature_sha32(r['feature'])==r['feature_sha'],'actual free feature bytes mismatch')
            if r['eventful']:
                committed.append(r['winner'])
            else:need(i==len(v['rows'])-1,'eventless row cannot commit or lead to another scored row')
            if committed and committed[-1]==EOS:need(i==len(v['rows'])-1,'post-EOS scored row')
        need(type(v['ticks']) is int and v['ticks']>=observed,'recorded free physical count below observed windows')
        # An independently labelled terminal is a necessary consistency check,
        # not proof that the archived scores were computed from the owner.
        need((v['finish']=='learned_eos')==bool(committed and committed[-1]==EOS),'learned EOS not actual eventful terminal')
        correct=bool(v['output']==v['expected'] and v['finish']=='learned_eos' and committed==ids and all(m['eventful']for m in v['mesh']))
        need(type(v['correct']) is bool and correct==v['correct'],'strict free content/EOS recomputation mismatch')
        counts[sid]=correct
    return counts

def verify_teacher(l):
    n=check_lesson(l);observed=0;previous=-1
    teacher=l['writes'][0]['actual_teacher_trace']
    need(len(teacher)==2 and teacher[-1]==EOS and token(teacher[0]) and teacher[0]!=EOS,'fixed teacher content/EOS inventory')
    for i,(m,c) in enumerate(zip(l['mesh'],l['credit'])):
        ticks=frame(m);need(ticks[0]>previous and m['position']==i,'teacher physical chronology/position');previous=ticks[-1];observed+=len(ticks)
        v=c.get('local')
        if v is not None:
            need(m['eventful'] and v['pre_score_sha']==m['scores_sha'] and v['feature_sha']==m['feature_sha'] and v['target']==teacher[i],'teacher actual pre-score/read/target join')
            need(feature_sha32(v['feature'])==v['feature_sha'],'actual teacher feature bytes mismatch')
    need(type(l['ticks']) is int and l['ticks']>=observed,'teacher physical count below observed windows')
    return n

def slots(c,A):
    groups=[[s for s in A if s.startswith(f'train-{i}-')]for i in (0,1)]
    need(all(groups) and sum(map(len,groups))==len(A),'fixed two-context scope')
    return [i for i,g in enumerate(groups)if all(c[s]for s in g)]

def phase(x):
    out=historical_phase(x);sources=x['A']+x['AH'];verify_free(x['baseline'],sources)
    for mode,a in x['arms'].items():
        for l in a['lessons']:verify_teacher(l)
        for wave,rows in a['evaluations'].items():verify_free(rows,sources)
        counts=verify_free(a['evaluations'][str(x['waves'])],sources)
        expected=dict(train=sum(counts[s]for s in x['A']),held=sum(counts[s]for s in x['AH']),slots=slots(counts,x['A']))
        need(a['outcome']==expected,'phase outcome summary differs from strict recomputation')
    return out

def relation(x):
    out=historical_relation(x);old=x['A']+x['AH'];new=x['B']+x['BH'];need(not set(old)&set(new),'disjoint old/new fixed inventory')
    for l in x['lessons']:verify_teacher(l)
    for rows in x['evaluations'].values():verify_free(rows,old)
    initial=verify_free(x['evaluations'][str(x['a_waves'])],old)
    need(x['A_gate']==dict(full=all(initial[s]for s in x['A']),acquired_slots=slots(initial,x['A']),held_correct=sum(initial[s]for s in x['AH']),train_correct=sum(initial[s]for s in x['A'])),'A summary differs from strict recomputation')
    for mode,a in x['B_arms'].items():
        for l in a['lessons']:
            verify_teacher(l)
            for w in l['captured_old_witnesses']:
                need(w['source']in x['A'] and initial[w['source']] and w['owner_sha']==l['current_owner_before'],'current acquired training source witness only')
                need(feature_sha32(w['feature'])==w['feature_sha'] and digest(w['scores_sha']),'actual old witness feature/score receipt')
                ids=x['evaluations'][str(x['a_waves'])][w['source']]['expected_ids'];i=w['position']
                need(type(i) is int and 0<=i<len(ids) and w['prefix']==ids[:i] and w['target']==ids[i] and math.isfinite(w['target_margin']) and w['target_margin']>0,'old witness target/prefix/margin')
        for rows in a['evaluations'].values():verify_free(rows,old+new)
        counts=verify_free(a['evaluations'][str(x['B_waves'])],old+new)
        expected=dict(A_previous_correct=sum(initial.values()),A_retained=sum(initial[s] and counts[s]for s in old),A_all_correct=sum(counts[s]for s in old),B_correct=sum(counts[s]for s in new),guarded_old_current_rows=sum(len(l['captured_old_witnesses'])for l in a['lessons']))
        need(a['outcome']==expected,'B summary differs from strict recomputation')
    return out

def partial_balanced(x,complete_reference):
    """Fixed interrupted seed7613 training-only arm; never outputs a free result."""
    need(x['status']!='complete' and x['modes']==['phase_balanced'] and set(x['arms'])=={'phase_balanced'},'partial balanced scope')
    need(complete_reference['status']=='complete' and x['source_pins']==complete_reference['source_pins'] and x['seed']==complete_reference['seed'] and x['shape']==complete_reference['shape'] and x['root_sha']==complete_reference['root_sha'] and x['A']==complete_reference['A'] and x['AH']==complete_reference['AH'] and x['baseline']==complete_reference['baseline'],'exact same initial root and cold receipts')
    a=x['arms']['phase_balanced'];need(a['root_restored'] and not a['evaluations'] and [l['sid']for l in a['lessons']]==x['A']*x['waves'],'partial fixed completed training schedule/restore only')
    verify_free(x['baseline'],x['A']+x['AH'])
    n=positive=0
    for l in a['lessons']:
        n+=verify_teacher(l);witnesses=l['witnesses'];by_source={w['source']:w for w in witnesses}
        need(len(by_source)==len(witnesses) and set(by_source)==set(x['witnesses']),'exact current training witnesses')
        for w in witnesses:need(w['owner']==l['witness_owner'] and w['source_bound'] is True and feature_sha32(w['feature'])==w['feature_sha'],'partial current source feature witness')
        for c in l['credit']:
            v=c.get('local')
            if v is None:continue
            q=v['certificate'];name='stop' if c['target']==EOS else 'content';need(q['phase']==name and q['protected_score_move']<=4e-6,'partial rounded protection/phase')
            selected=[w for w in witnesses if name=='stop' or w['context']!=q['source_context']]
            need(q['witness_count']==len(selected) and [(w['source'],w['feature_sha'])for w in q['witnesses']]==[(w['source'],w['feature_sha'])for w in selected],'partial actual current phase witness span')
            if name=='content':
                need(q.get('balanced_content') is True,'partial balanced content receipt')
                if not q.get('excluded'):
                    w=by_source[q['balanced_source']]
                    need(w['context']==q['source_context'] and w['feature_sha']==q['balanced_feature_sha'] and q['balanced_live_support']>0 and q['effective_norm']>0,'partial positive same-context current support')
                    positive+=1
    return dict(status='partial_training_only',native_scored=n,train_ticks=sum(l['ticks']for l in a['lessons']),witness_ticks=sum(l['witness_ticks']for l in a['lessons']),positive_balanced=positive,root_restored=True,final_evaluation_complete=False)
