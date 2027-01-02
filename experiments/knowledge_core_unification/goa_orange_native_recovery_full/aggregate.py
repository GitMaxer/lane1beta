"""Summarize verified public complete responses, not first-token gains."""
from collections import Counter
from pathlib import Path
import gzip,json,sys
from .study import SOURCE,SEEDS,MODES,CAPS,CHECKPOINTS,results_gate


def one(r):
    q=r['qualification'];o=r['official_score'];s=r['scores'];first_target=bool(s and s[0]['event']and s[0]['winner']==q['expected']);
    if q['qualified']:continuation='complete'
    elif not first_target:continuation='wrong_or_eventless_onset'
    elif len(r['tokens'])==1 and r['finish']=='no_mesh_event':continuation='content_exact_but_eventless_eos'
    elif len(r['tokens'])>1 and r['tokens'][1]==q['expected']:continuation='repeated_target_instead_of_eos'
    elif len(r['tokens'])>1:continuation='other_continuation_instead_of_eos'
    else:continuation='unqualified_completion'
    return dict(continuation=continuation,prompt=r['prompt'],held=r['held'],target=q['expected'],tokens=r['tokens'],decisions=r['decisions'],finish=r['finish'],official_complete=o['completed_correct'],qualified=q['qualified'],first_target=bool(s and s[0]['event']and s[0]['winner']==q['expected']),first_event=bool(s and s[0]['event']),empty_eos=not r['tokens']and r['finish']=='learned_eos',eventless=o['eventless_decisions'],ticks=r['ticks'],extra_ticks=r['recovery']['extra_ticks_used'],extra_windows=r['recovery']['extra_windows_used'],earned=q['earned'])


def pair(a,b):
    assert a['cap']==0 and b['cap']==2 and a['prompt']==b['prompt']
    # Actual prefix includes physical prep and all committed cap0 windows. A
    # recovery arm may proceed beyond a cap0 eventless terminal, not overwrite.
    aa=a['tick_seals'];bb=b['tick_seals'];prefix=len(bb)>=len(aa)and aa==bb[:len(aa)]
    x,y=one(a),one(b)
    return dict(prompt=a['prompt'],cap0=x,cap2=y,exact_physical_prefix=prefix,first_event_recovered=not x['first_event']and y['first_event'],new_complete=not x['qualified']and y['qualified'],lost_complete=x['qualified']and not y['qualified'],same_output=(x['tokens'],x['finish'])==(y['tokens'],y['finish']),same_effective_query_all_observed_prefix=all(q['actual_query']==p['actual_query']for q,p in zip(a['decoder_features'],b['decoder_features'])))


def summarize_group(r):
    stages={}
    for checkpoint in CHECKPOINTS:
        x=r['stages'][str(checkpoint)];rows=x['rows'];pairs=[pair(a,b)for a,b in zip(rows[::2],rows[1::2],strict=True)];metrics={}
        for c in CAPS:
            y=[p[f'cap{c}']for p in pairs];positives=[q for q in y if q['qualified']];metrics[str(c)]=dict(n=len(y),positive=len(positives),official_complete=sum(q['official_complete']for q in y),nonempty=sum(bool(q['tokens'])for q in y),empty_eos=sum(q['empty_eos']for q in y),first_target=sum(q['first_target']for q in y),first_event=sum(q['first_event']for q in y),eventless_rollouts=sum(q['eventless']>0 for q in y),held_n=sum(q['held']for q in y),held_positive=sum(q['held']for q in positives),distinct_targets=sorted({q['target']for q in positives}),distinct_held_targets=sorted({q['target']for q in positives if q['held']}),continuation=dict(Counter(q['continuation']for q in y)),ticks=sum(q['ticks']for q in y),extra_windows=sum(q['extra_windows']for q in y),extra_ticks=sum(q['extra_ticks']for q in y))
        stages[str(checkpoint)]=dict(metrics=metrics,pairs=pairs,bank_count=x['bank']['count'],bank_trace_status=x['bank']['trace_status'])
    for c in CAPS:assert results_gate(r['stages'],c)==r['gates'][str(c)]
    return dict(seed=r['seed'],mode=r['mode'],initial_weight=r['initial_weight'],gates=r['gates'],stages=stages,physical_ticks=r['physical_ticks'],train_ticks=sum(x['ticks']for x in r['training']),train_lessons=len(r['training']),actual_teacher_positions=sum(len(x['physical'])for x in r['training']),eventful_teacher_positions=sum(p['mesh_event']for x in r['training']for p in x['physical']),source_checks=sum(x['validation']['active_source_exact']for s in r['stages'].values()for x in s['rows']),gate_checks=sum(x['validation']['token_gate_rows']for s in r['stages'].values()for x in s['rows']))


def summary(rows):
    assert {(r['seed'],r['mode'])for r in rows}=={(s,m)for s in SEEDS for m in MODES}
    groups=[summarize_group(r)for r in rows];assert len({r['initial_weight']for r in groups})==len(SEEDS)and all(len({r['initial_weight']for r in groups if r['seed']==s})==1 for s in SEEDS)
    totals={}
    for mode in MODES:
        gg=[g for g in groups if g['mode']==mode];metrics={}
        for k in CHECKPOINTS:
            m={}
            for c in CAPS:
                metrics_rows=[g['stages'][str(k)]['metrics'][str(c)]for g in gg];m[str(c)]={q:sum(r[q]for r in metrics_rows)for q in ('n','positive','official_complete','nonempty','empty_eos','first_target','first_event','eventless_rollouts','held_n','held_positive','ticks','extra_windows','extra_ticks')};m[str(c)]['continuation']=dict(sum((Counter(r['continuation'])for r in metrics_rows),Counter()));m[str(c)]['owners_distinct_positive']=sum(len(r['distinct_targets'])>=2 for r in metrics_rows);m[str(c)]['owners_distinct_held_positive']=sum(len(r['distinct_held_targets'])>=2 for r in metrics_rows)
            pairs=[p for g in gg for p in g['stages'][str(k)]['pairs']];m['paired']=dict(n=len(pairs),prefix_exact=sum(p['exact_physical_prefix']for p in pairs),first_event_recovered=sum(p['first_event_recovered']for p in pairs),new_complete=sum(p['new_complete']for p in pairs),lost_complete=sum(p['lost_complete']for p in pairs),same_output=sum(p['same_output']for p in pairs));metrics[str(k)]=m
        totals[mode]=dict(qualified_by_cap={str(c):sum(g['gates'][str(c)]['qualified']for g in gg)for c in CAPS},train_ticks=sum(g['train_ticks']for g in gg),train_lessons=sum(g['train_lessons']for g in gg),actual_teacher_positions=sum(g['actual_teacher_positions']for g in gg),eventful_teacher_positions=sum(g['eventful_teacher_positions']for g in gg),physical_ticks=sum(g['physical_ticks']for g in gg),stages=metrics)
    return dict(source=SOURCE,seeds=SEEDS,modes=MODES,caps=CAPS,checkpoints=CHECKPOINTS,owner_count=len(groups),qualified=sum(g['gates'][str(c)]['qualified']for g in groups for c in CAPS),physical_ticks=sum(g['physical_ticks']for g in groups),public_native_reads=sum(len(s['rows'])for r in rows for s in r['stages'].values()),source_checks=sum(g['source_checks']for g in groups),gate_checks=sum(g['gate_checks']for g in groups),goa_exposure=False,totals=totals,groups=groups)


if __name__=='__main__':
    rows=[]
    for p in sys.argv[1:]:
        v=json.loads(Path(p).read_text());assert v['source']==SOURCE;rows.extend(v['rows'])
    s=summary(rows);p=Path(__file__).parent
    (p/'SUMMARY.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    for r in rows:(p/f"RESULT_{r['seed']}_{r['mode']}.json.gz").write_bytes(gzip.compress(json.dumps(r,allow_nan=False,separators=(',',':')).encode(),mtime=0))
