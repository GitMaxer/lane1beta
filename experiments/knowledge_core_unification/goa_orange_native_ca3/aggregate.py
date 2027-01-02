"""Summarize strictly passive native CA3 observations and mode comparisons."""
from pathlib import Path
import gzip,json,sys
from .diagnostic import SOURCE,SEEDS,MODES,RETRIEVAL_MIN,RECRUIT_MERGE
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4


def first(x):
    p=next(r for r in x['physical']if r['position']==0);s=next(r for r in x['scores']if r['position']==0 and r['prefix']==[]);f=next(r for r in x['features']if r['position']==0 and r['prefix']==[])
    return dict(raw=x['raw_sha'],cleanup=x['cleanup'][0]['cleaned_sha'],prep=x['prep'][0]['prep_sha'],query=x['query_sha'],presented=p['presented'],frames=n4.seal(p['frames']),raw_feature=f['raw_feature_sha'],feature=f['decoder_feature_sha'],score=s['score_sha'],event=s['event'],prep_ticks=x['prep'][0]['end']-x['prep'][0]['start'],ticks=x['ticks'],tokens=x['tokens'],finish=x['finish'],positive=x['qualification']['qualified'])


def pair(rows,mode):
    a,b=[first(x)for x in rows if x['mode']==mode]
    return dict(equal={k:a[k]==b[k]for k in ('raw','cleanup','prep','query','presented','frames','raw_feature','feature','score','tokens','finish')},both_eventful=a['event']and b['event'],both_eventless=not(a['event']or b['event']),rows=[a,b])


def summary(rows):
    assert {r['seed']for r in rows}==set(SEEDS)and len({r['initial_weight']for r in rows})==len(SEEDS)
    groups=[]
    for r in rows:
        t1,t2=r['training'];a=t1['imprints'][0];b=t2['imprints'][0];s=t2['cleanup'][0]
        training=dict(first_expected=t1['expected'],second_expected=t2['expected'],different_raw=t1['cleanup'][0]['raw_sha']!=s['raw_sha'],same_cleaned=t1['cleanup'][0]['cleaned_sha']==s['cleaned_sha'],first_route=a['expected_route'],second_route=b['expected_route'],first_count=t1['bank_after']['count'],second_count=t2['bank_after']['count'],first_trace=t1['bank_after']['trace_status'],second_trace=t2['bank_after']['trace_status'],raw_cosine=b['raw_cosine'],actual_imprint_cosine=b['query_cosine'],actual_normalized_cleanup_imprint_exact=b['normalized_cleaned_exact'],hypothetical_raw_append_condition=b['raw_update_meeting_append_condition'],actual_score=s['terms']['scores'],actual_drive=s['terms']['sdr_drive'],actual_turn=s['terms']['turn'],actual_salience=s['terms']['salience_gate'],actual_habituation=s['terms']['habituation'],actual_cos=s['terms']['cosine'])
        stages={k:{mode:pair(z['rows'],mode)for mode in MODES}for k,z in r['stages'].items()}
        groups.append(dict(seed=r['seed'],physical_ticks=r['physical_ticks'],training=training,stages=stages))
    stages={}
    for step in ('0','1','2'):
        stages[step]={}
        for mode in MODES:
            pairs=[g['stages'][step][mode]for g in groups]
            stages[step][mode]=dict(pair_count=len(pairs),both_eventful=sum(x['both_eventful']for x in pairs),both_eventless=sum(x['both_eventless']for x in pairs),equal={k:sum(p['equal'][k]for p in pairs)for k in pairs[0]['equal']},positive=sum(r['positive']for p in pairs for r in p['rows']),prep_ticks=sum(r['prep_ticks']for p in pairs for r in p['rows']),ticks=sum(r['ticks']for p in pairs for r in p['rows']))
    return dict(source=SOURCE,seeds=SEEDS,owner_count=len(rows),retrieval_min=RETRIEVAL_MIN,recruit_merge=RECRUIT_MERGE,actual_stock_lessons=sum(len(r['training'])for r in rows),cleanup_calls=sum(len(t['cleanup'])for r in rows for t in r['training'])+sum(len(x['cleanup'])for r in rows for s in r['stages'].values()for x in s['rows']),actual_imprint_calls=sum(len(t['imprints'])for r in rows for t in r['training']),read_only_requests=sum(len(s['rows'])for r in rows for s in r['stages'].values()),physical_ticks=sum(r['physical_ticks']for r in rows),goa_exposure=False,alternative_training=False,groups=groups,stages=stages)


if __name__=='__main__':
    rows=[]
    for p in sys.argv[1:]:
        v=json.loads(Path(p).read_text());assert v['source']==SOURCE;rows.extend(v['rows'])
    s=summary(rows);p=Path(__file__).parent
    (p/'SUMMARY.json').write_text(json.dumps(s,indent=2,allow_nan=False)+'\n')
    (p/'RESULTS.json.gz').write_bytes(gzip.compress(json.dumps(rows,allow_nan=False,separators=(',',':')).encode(),mtime=0))
