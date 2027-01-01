"""Summarize actual native receipts, retain full denominator and refusals."""
from __future__ import annotations
import argparse, json, lzma, collections
from pathlib import Path
import numpy as np

def load(p):
    p=Path(p)
    return json.loads(lzma.decompress(p.read_bytes()) if p.suffix=='.xz' else p.read_bytes())

def collisions(log):
    clean=collections.defaultdict(list);raw=collections.defaultdict(list);presented=collections.defaultdict(list)
    for r in log:
        if r.get('kind') in ('ca3_observation','pre_read'):
            clean[r['prompt']].append(r.get('cleaned'))
            raw[r['prompt']].append(r['raw'])
            presented[r['prompt']].append(r['presented'])
    first=[r for r in log if r.get('kind')=='post_read' and r.get('pos')==0]
    return dict(prompts=len(clean),unique_raw_tuple=len(set(map(tuple,raw.values()))),unique_ca3_tuple=len(set(map(tuple,clean.values()))),
         unique_pre_presented_tuple=len(set(map(tuple,presented.values()))),
         post_initial_reads=len(first),unique_post_raw=len({r['raw']for r in first}),
         unique_post_presented=len({r['presented']for r in first}),unique_post_transported=len({r.get('physical_transport')for r in first}),
         post_admitted=sum(bool(r['admitted'])for r in first))

def stage(v):
    ev=v['evaluation'];tr=v['train_transport'];er=v['eval_transport']
    kinds=('post_read','pre_read')
    plan=lambda rows:collections.Counter(r.get('plan','none')for r in rows if r.get('kind')in kinds)
    costrows=[r['operator_cost'] for r in er if r.get('kind')in kinds and 'operator_cost'in r]
    cost={k:float(np.mean([r[k]for r in costrows])) for k in costrows[0]} if costrows else {}
    p=v.get('provider',{})
    sequences=[]
    for row in tr:
        if row.get('kind')=='post_read':
            if row.get('pos')==0 or not sequences:sequences.append([])
            sequences[-1].append(row.get('plan'))
    train_sequence_audit=dict(queries=len(sequences),queries_within_plan_switch=sum(len(set(q))>1 for q in sequences),
        token_count_hist=dict(collections.Counter(len(q)for q in sequences)))
    weights={k:float(sum(w.get(k,0)for w in v['weights'])) for k in set().union(*(w.keys()for w in v['weights'])) if 'delta_norm'in k or 'spiking_updates'in k}
    return dict(train_ticks=v['train_ticks'],eval_ticks=ev['physical_ticks'],
        clock_ledger_exact=v['train_ticks']==v['train_timed_ticks'] and ev['physical_ticks']==v['eval_timed_ticks'],
        metrics=v['metrics'],reader_us=v['eval_reader_us'],physical_ms=v['eval_physical_ms'],
        observed_vocabulary=ev.get('registered_vocab_count'),raw_native_receipts_verified=ev.get('observed_rollout_receipts_verified'),
        operator_bytes=v['operator_bytes'],weights=weights,train_plan=dict(plan(tr)),eval_plan=dict(plan(er)),mean_cost=cost,train_sequence_audit=train_sequence_audit,
        selector=p.get('selector'),selector_frozen=p.get('selector_frozen_during_held'),selector_pin=p.get('selector_pin'),
        strong_cal_fixed=p.get('chosen_fixed'),cal_metrics=p.get('cal_metrics'),feedback_scope=p.get('feedback_scope','per_token'),
        cost_prior_type=p.get('cost_prior_type'),declared_plan_costs=p.get('declared_plan_costs'),declared_work_cap=p.get('declared_work_cap'),feedback=len(p.get('feedback',[])),
        feedback_success=sum(r['success']for r in p.get('feedback',[])),feedback_native_winner_checked=sum(r.get('native_winner_agrees') is True for r in p.get('feedback',[])),
        collisions=collisions(er))


OBJECTS=('Alice','Boris','Sarah','David','Edgar','Fiona','George','Helen','Emily','James','Kevin','Laura')
RELATIONS=('carry','follow','guide','visit','watch','help')
CONTEXTS=('garden','library','market','station')
def source_audit(v,source,words):
    # Independent evaluator only; answer not passed into source/native read.
    import ast
    by_prompt={}
    a,b,c=(source['labels_'+k] for k in ('a','b','c'))
    for r in v['evaluation']['rows']:
        key=ast.literal_eval(r['case_id'].split('-')[-1]);o,rel,ctx=key
        prompt=f'In {CONTEXTS[ctx]}, report the badge for {OBJECTS[o]} performing {RELATIONS[rel]}.'
        y=int((a[o]+c[ctx])%3 if ctx==0 else (b[rel]+c[ctx])%3 if ctx==1 else (a[o]*b[rel]+c[ctx])%3 if ctx==2 else (a[o]+b[rel]+c[ctx])%3)
        by_prompt[prompt]=(y,r,words[y])
    counts=collections.Counter();groups=collections.defaultdict(list);ca3=collections.defaultdict(list)
    for r in v['eval_transport']:
        k=r.get('kind');p=r.get('prompt')
        if p not in by_prompt:continue
        if k in ('ca3_observation','pre_read'):ca3[p].append(r.get('cleaned'))
        if k=='post_read':groups[p].append(r)
    for p,rows in groups.items():
        first=next((x for x in rows if x.get('pos')==0),None)
        if first is None:continue
        y,row,target=by_prompt[p];pred=np.asarray(first.get('resonance')).sum(0)
        if first.get('plan')!='stock':
            source_ok=int(pred.argmax())==y
            native_ok=bool(row['completed_correct'])
            counts['source_n']+=1;counts['source_correct']+=int(source_ok)
            counts['source_correct_native_wrong']+=int(source_ok and not native_ok)
        counts['queries']+=1
        counts['plan_switched']+=int(len({x.get('plan')for x in rows})>1)
        if len(rows)>1:
            counts['multi_token_queries']+=1
            counts['gate_weight_changed']+=int(any(x.get('g')!=rows[0].get('g') for x in rows[1:]))
            counts['zone_changed']+=int(any(x.get('pages')!=rows[0].get('pages') for x in rows[1:]))
            counts['h_digest_changed']+=int(len({x.get('frame')for x in rows})>1)
    crowd=collections.defaultdict(set)
    for p,h in ca3.items():crowd[tuple(h)].add(by_prompt[p][0])
    counts['ca3_mixed_label_groups']=sum(len(y)>1 for y in crowd.values())
    counts['ca3_unique_groups']=len(crowd)
    return dict(counts)

def summarize(d):
    out=dict(seed=d['seed'],status=d['status'],runtime_blobs=d.get('runtime_blobs'),runtime_versions=d.get('runtime_versions'),
             error=d.get('error'),restored_exact=d.get('restored_exact',False),a_waves=d.get('a_waves',2),source_pins=d.get('source_pins'),
             experiment_metadata=d.get('experiment_metadata'),initial_projector_pin=d.get('initial_projector_pin'),arms={})
    ticks=0;causal_ticks=0
    for name,a in d['arms'].items():
        e={s:stage(v)for s,v in a['stages'].items()if v.get('status')=='complete'}
        for st,s in e.items():
            ticks+=s['train_ticks']+s['eval_ticks']
            s['source_audit']=source_audit(a['stages'][st],d['source'],d['words'])
        out['arms'][name]=e
        if 'A'in e and 'B'in e:
            before={x['case_id'] for x in a['stages']['A']['evaluation']['rows'] if x['completed_correct']}
            after={x['case_id'] for x in a['stages']['B']['evaluation']['rows'] if x['completed_correct']}
            e['retention']=dict(retained=len(before&after),prior_correct=len(before),rate=len(before&after)/len(before) if before else None)
        if 'causal_panel'in a:
            cp=a['causal_panel'];c={}
            for r in ('stock','post','post_sham'):
                if r not in cp:continue
                q=cp[r];causal_ticks+=q['evaluation']['physical_ticks']
                c[r]=dict(correct=q['evaluation']['completed_correct'],n=q['evaluation']['case_count'],
                    ticks=q['evaluation']['physical_ticks'],timed_ticks=q['timed_ticks'])
            if len(c)==3:
                def initial(z,kind,key):
                    return {x['prompt']:x.get(key)for x in z['log']if x.get('kind')==kind and x.get('pos')==0}
                stock,post,sham=[cp[r]for r in ('stock','post','post_sham')]
                def diff(x,y,kind,key):
                    A=initial(x,kind,key);B=initial(y,kind,key)
                    return dict(n=len(set(A)&set(B)),changed=sum(A[k]!=B[k]for k in set(A)&set(B)))
                c.update(ca3_prep_exact=cp.get('ca3_prep_exact'),post_vs_stock=dict(input=diff(stock,post,'physical_window','input'),
                    scores=diff(stock,post,'token_result','score_hash'),winner=diff(stock,post,'token_result','winner')),
                    post_vs_sham=dict(input=diff(post,sham,'physical_window','input'),scores=diff(post,sham,'token_result','score_hash'),
                    winner=diff(post,sham,'token_result','winner')))
            e['causal_panel']=c
        if 'histogram_sham'in a:
            z=a['histogram_sham']
            hs={k:z.get(k)for k in ('status','changed','ca3_prep_exact','actual_plan_hist')}
            if z.get('status')=='complete':
                r=z['evaluation'];causal_ticks+=r['physical_ticks']
                hs.update(correct=r['completed_correct'],n=r['case_count'],ticks=r['physical_ticks'],timed_ticks=z['timed_ticks'],
                          true_correct=a['stages']['B']['evaluation']['completed_correct'],true_ticks=a['stages']['B']['evaluation']['physical_ticks'])
                def first(log,kind):return {x['prompt']:x for x in log if x.get('kind')==kind and x.get('pos')==0}
                orig=a['stages']['B']['eval_transport'];shuffled=z['log']
                p1,p2=first(orig,'post_read'),first(shuffled,'post_read')
                q1,q2=first(orig,'token_result'),first(shuffled,'token_result')
                detail={}
                for changed in (True,False):
                    ps=[p for p in set(p1)&set(p2) if (p1[p]['plan']!=p2[p]['plan'])==changed]
                    detail['changed_plan'if changed else 'unchanged_plan']=dict(n=len(ps),
                      input_changed=sum(p1[p].get('physical_transport')!=p2[p].get('physical_transport')for p in ps),
                      scores_changed=sum(q1[p].get('score_hash')!=q2[p].get('score_hash')for p in ps),
                      winner_changed=sum(q1[p].get('winner')!=q2[p].get('winner')for p in ps))
                hs['first_physical_specificity']=detail
            e['histogram_sham']=hs
    out['completed_stage_ticks']=ticks;out['same_owner_causal_ticks']=causal_ticks;out['physical_ticks']=ticks+causal_ticks
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    res=[summarize(load(p))for p in a.paths]
    a.out.write_text(json.dumps(res,allow_nan=False,indent=2))
    print('physical_ticks',sum(x['physical_ticks']for x in res))
