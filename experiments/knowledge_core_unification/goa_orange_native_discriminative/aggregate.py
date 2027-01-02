"""Read exact receipts, distinguish collisions from eventless/empty EOS."""
from itertools import combinations
from collections import Counter
from pathlib import Path
import gzip,json,sys
from .study import SOURCE,SEEDS,ARMS,stock_gate
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4


def first(row):
    p=next((x for x in row['physical'] if x['position']==0),None)
    f=next((x for x in row['features'] if x['position']==0 and x['prefix']==[]),None)
    s=next((x for x in row['scores'] if x['position']==0 and x['prefix']==[]),None)
    assert p is not None and f is not None and s is not None
    want=row['qualification']['expected'];margin=None
    if s['event']:
        j=s['ids'].index(want);margin=float(s['score_values'][j]-max(v for k,v in enumerate(s['score_values'])if k!=j))
    clean=n4.seal([v['ca3'] for v in row['ca3_history']]) if row.get('ca3_history') else row['ca3_sha']
    return dict(raw=row['input_sha'],cleanup=clean,ca3=row['ca3_sha'],presented=p['presented'],frames=n4.seal(p['frames']),raw_feature=f['raw_feature_sha'],feature=f['decoder_feature_sha'],score=s['score_sha'],event=s['event'],winner=s['winner'],target=want,margin=margin,feature_norm=f['feature_norm'])


def localization(rows):
    x=[first(r)for r in rows];pairs=[(a,b)for a,b in combinations(x,2)if a['target']!=b['target']];eligible=[(a,b)for a,b in pairs if a['event']and b['event']];fields=('raw','cleanup','ca3','presented','frames','raw_feature','feature','score')
    def analyze(pp):
        return dict(n=len(pp),equal={k:sum(a[k]==b[k]for a,b in pp)for k in fields},earliest_equal=dict(Counter(next((k for k in fields if a[k]==b[k]),'none')for a,b in pp)))
    return dict(all_pairs=analyze(pairs),eventful_pairs=analyze(eligible),unique={k:len({a[k]for a in x})for k in fields},first_rows=x)


def summarize_group(r):
    assert stock_gate(r['rows']['A'],r['rows']['B'])==r['gate']
    stage={}
    for key,rows in r['rows'].items():
        stage[key]=dict(queries=len(rows),positive=sum(x['qualification']['qualified']for x in rows),nonempty=sum(bool(x['tokens'])for x in rows),natural_eos=sum(x['finish']=='learned_eos'for x in rows),empty_eos=sum(not x['tokens']and x['finish']=='learned_eos'for x in rows),no_mesh=sum(x['finish']=='no_mesh_event'for x in rows),first_eventful=sum(first(x)['event']for x in rows),distinct_actual_output=len({tuple(x['tokens'])for x in rows}),observer_parity=sum(x.get('historical_stock_observer_exact',False)for x in rows),localization=localization(rows))
    lesson=[dict(stage=x['stage'],updates=x['row']['updates'],dendritic_updates=x['row']['dendritic_updates'],ticks=x['row']['ticks'],eventful=sum(p['mesh_event']for p in x['row']['physical']),positions=len(x['row']['physical']))for x in r['training']]
    first_lesson=r['training'][0];second_lesson=r['training'][1];first_trace=first_lesson['row']['ca3'];second_trace=second_lesson['row']['ca3']
    collapsed_second=bool(first_trace and second_trace and first_lesson['expected']!=second_lesson['expected'] and first_trace[0]['raw']!=second_trace[0]['raw'] and first_trace[0]['ca3']==second_trace[0]['ca3'])
    training_cleanup=[dict(wave=x['wave'],source=x['source'],expected=x['expected'],ca3=x['row']['ca3'],hippocampal_episodes=x['row']['hippocampal_episodes'])for x in r['training']]
    return dict(seed=r['seed'],arm=r['arm'],second_lesson_collapsed=collapsed_second,training_cleanup=training_cleanup,initial_weight=r['initial_weight'],final_weight=r['final_weight'],gate=r['gate'],stages=stage,physical_ticks=r['physical_ticks'],lessons=lesson)


def summarize(rows):
    assert {(r['seed'],r['arm'])for r in rows}=={(s,a)for s in SEEDS for a in ARMS}
    groups=[summarize_group(r)for r in rows]
    assert all(len({r['initial_weight']for r in groups if r['seed']==s})==1 for s in SEEDS)
    assert len({r['initial_weight']for r in groups})==len(SEEDS)
    totals={}
    for a in ARMS:
        ss=[r for r in groups if r['arm']==a];totals[a]={}
        for stage in ('cold','A','B'):
            vals=[r['stages'][stage]for r in ss];v={k:sum(x[k]for x in vals)for k in ('queries','positive','nonempty','natural_eos','empty_eos','no_mesh','first_eventful','observer_parity')}
            for name in ('all_pairs','eventful_pairs'):
                ll=[x['localization'][name]for x in vals];v[name]=dict(n=sum(q['n']for q in ll),equal={k:sum(q['equal'][k]for q in ll)for k in ll[0]['equal']})
            totals[a][stage]=v
        totals[a]['learned_lessons']=sum(len(r['lessons'])for r in ss);totals[a]['physical_ticks']=sum(r['physical_ticks']for r in ss);totals[a]['actual_teacher_positions']=sum(x['positions']for r in ss for x in r['lessons']);totals[a]['eventful_teacher_positions']=sum(x['eventful']for r in ss for x in r['lessons']);totals[a]['spiking_updates']=sum(x['updates']for r in ss for x in r['lessons'])
    return dict(source=SOURCE,seeds=SEEDS,arms=ARMS,owners=len(rows),qualified=sum(r['gate']['qualified']for r in groups),discriminative_A=sum(r['gate']['discriminative_a']for r in groups),discriminative_B=sum(r['gate']['discriminative_b']for r in groups),total_ticks=sum(r['physical_ticks']for r in groups),goa_exposure=False,totals=totals,groups=groups)


if __name__=='__main__':
    rows=[]
    for p in sys.argv[1:]:
        v=json.loads(Path(p).read_text());assert v['source']==SOURCE;rows.extend(v['rows'])
    r=summarize(rows);p=Path(__file__).parent
    (p/'SUMMARY.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    (p/'RESULTS.json.gz').write_bytes(gzip.compress(json.dumps(rows,allow_nan=False,separators=(',',':')).encode(),mtime=0))
