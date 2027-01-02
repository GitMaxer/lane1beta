"""Summarize actual native writer recruitment and complete free gate."""
from collections import defaultdict,Counter
from itertools import combinations
from pathlib import Path
import gzip,json,sys
from .study import SOURCE,SEEDS,MODES
from experiments.knowledge_core_unification.goa_orange_native_discriminative import study as n6
from experiments.knowledge_core_unification.goa_orange_native_ca3.aggregate import first


def stage_summary(stage):
    rows=stage['rows'];rr=[(first(x),x['qualification']['expected'])for x in rows];pairs=[(a,b)for (a,i),(b,j)in combinations(rr,2)if i!=j];active=[(a,b)for a,b in pairs if a['event']and b['event']]
    keys=('raw','cleanup','prep','query','presented','frames','raw_feature','feature','score')
    def loc(x):return dict(n=len(x),equal={k:sum(a[k]==b[k]for a,b in x)for k in keys})
    cross=[]
    for r in stage['cross_seen']:
        q=next(x for x in rows if x['prompt']==r['prompt']);a,b=first(q),first(r);cross.append(dict(prompt=r['prompt'],primary=q['mode'],other=r['mode'],same={k:a[k]==b[k]for k in keys+('event','tokens','finish')},primary_positive=a['positive'],other_positive=b['positive']))
    return dict(n=len(rows),positive=sum(x['qualification']['qualified']for x in rows),nonempty=sum(bool(x['tokens'])for x in rows),empty_eos=sum(not x['tokens']and x['finish']=='learned_eos'for x in rows),no_mesh=sum(x['finish']=='no_mesh_event'for x in rows),first_eventful=sum(x['scores'][0]['event']for x in rows),held_positive=sum(x['qualification']['qualified']and x['held']for x in rows),held_n=sum(x['held']for x in rows),opposing=loc(pairs),eventful_opposing=loc(active),results=[dict(prompt=x['prompt'],expected=x['qualification']['expected'],tokens=x['tokens'],finish=x['finish'],held=x['held'],positive=x['qualification']['qualified'],cleanup=x['cleanup'][0]['cleaned_sha'],query=x['query_sha'],score=x['scores'][0]['score_sha'])for x in rows],bank_count=stage['bank']['count'],bank_trace_status=stage['bank']['trace_status'],cross_seen=cross)


def summarize_group(r):
    assert n6.stock_gate(r['stages']['A']['rows'],r['stages']['B']['rows'])==r['gate']
    src_poles=defaultdict(set);pole_src=defaultdict(set);imprints=[];routes=Counter()
    for lesson in r['training']:
        key=''.join(chr(97+i)for i in lesson['key'])
        for p in lesson['imprints']:
            src_poles[key].add(p['actual_pole']);pole_src[p['actual_pole']].add(key);routes[p['expected_route']]+=1
            imprints.append(dict(wave=lesson['wave'],source=key,expected=lesson['expected'],raw_cos=p['raw_cosine'],actual_imprint_cos=p['query_cosine'],action=p['expected_route'],pole=p['actual_pole'],normalized_cleaned_exact=p['normalized_cleaned_exact'],normalized_preparatory_exact=p['normalized_preparatory_exact'],bank_count=lesson['bank_after']['count'],bank_trace_status=lesson['bank_after']['trace_status'],cleanup_winner=lesson['cleanup'][0]['actual_index'],cleanup_score=lesson['cleanup'][0]['actual_resonance']))
    return dict(seed=r['seed'],mode=r['mode'],initial_weight=r['initial_weight'],gate=r['gate'],physical_ticks=r['physical_ticks'],stage={k:stage_summary(v)for k,v in r['stages'].items()},
        lessons=len(r['training']),train_ticks=sum(x['ticks']for x in r['training']),actual_teacher_positions=sum(len(x['physical'])for x in r['training']),eventful_teacher_positions=sum(p['mesh_event']for x in r['training']for p in x['physical']),spiking_updates=sum(x['updates']for x in r['training']),dendritic_updates=sum(x['dendritic_updates']for x in r['training']),imprints=imprints,cleanup_calls=sum(len(x['cleanup'])for x in r['training'])+sum(len(x['cleanup'])for s in r['stages'].values()for k in ('rows','cross_seen')for x in s[k]),routes=dict(routes),
        source_poles={k:sorted(v)for k,v in src_poles.items()},pole_sources={str(k):sorted(v)for k,v in pole_src.items()},sources_fragmented=sum(len(v)>1 for v in src_poles.values()),poles_shared=sum(len(v)>1 for v in pole_src.values()))


def summarize(rows):
    assert {(r['seed'],r['mode'])for r in rows}=={(s,m)for s in SEEDS for m in MODES}
    gg=[summarize_group(r)for r in rows]
    assert len({r['initial_weight']for r in gg})==len(SEEDS)and all(len({r['initial_weight']for r in gg if r['seed']==s})==1 for s in SEEDS)
    totals={}
    for mode in MODES:
        groups=[r for r in gg if r['mode']==mode];stages={}
        for phase in ('cold','fit2','A','B'):
            ss=[g['stage'][phase]for g in groups];o={k:sum(r[k]for r in ss)for k in ('n','positive','nonempty','empty_eos','no_mesh','first_eventful','held_positive','held_n','bank_count')};o['ambiguous_poles']=sum(r['bank_trace_status'].count('ambiguous')for r in ss);o['unique_poles']=sum(r['bank_trace_status'].count('unique')for r in ss)
            for k in ('opposing','eventful_opposing'):
                ll=[r[k]for r in ss];o[k]=dict(n=sum(x['n']for x in ll),equal={q:sum(x['equal'][q]for x in ll)for q in ll[0]['equal']})
            stages[phase]=o
        totals[mode]=dict(qualified=sum(g['gate']['qualified']for g in groups),discriminative_A=sum(g['gate']['discriminative_a']for g in groups),discriminative_B=sum(g['gate']['discriminative_b']for g in groups),physical_ticks=sum(g['physical_ticks']for g in groups),train_ticks=sum(g['train_ticks']for g in groups),actual_teacher_positions=sum(g['actual_teacher_positions']for g in groups),eventful_teacher_positions=sum(g['eventful_teacher_positions']for g in groups),spiking_updates=sum(g['spiking_updates']for g in groups),dendritic_updates=sum(g['dendritic_updates']for g in groups),sources_fragmented=sum(g['sources_fragmented']for g in groups),poles_shared=sum(g['poles_shared']for g in groups),stages=stages,routes=dict(sum((Counter(g['routes'])for g in groups),Counter())))
    return dict(source=SOURCE,seeds=SEEDS,modes=MODES,owners=len(rows),qualifying=sum(g['gate']['qualified']for g in gg),physical_ticks=sum(g['physical_ticks']for g in gg),actual_cleanups=sum(g['cleanup_calls']for g in gg),actual_imprints=sum(len(g['imprints'])for g in gg),goa_exposure=False,totals=totals,groups=gg)


if __name__=='__main__':
    rows=[]
    for p in sys.argv[1:]:
        v=json.loads(Path(p).read_text());assert v['source']==SOURCE;rows.extend(v['rows'])
    s=summarize(rows);p=Path(__file__).parent
    (p/'SUMMARY.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    (p/'RESULTS.json.gz').write_bytes(gzip.compress(json.dumps(rows,allow_nan=False,separators=(',',':')).encode(),mtime=0))
