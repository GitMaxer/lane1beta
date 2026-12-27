"""Post-hoc descriptive geometry of paired contrasts; no fit or parameter selection."""
import argparse,collections,gzip,json,math,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('receipts',nargs='+',type=Path);a=p.parse_args()
def cosine(u,v):
    n=math.sqrt(sum(x*x for x in u)*sum(x*x for x in v));return sum(x*y for x,y in zip(u,v))/n if n else None
def mean(xs):return statistics.mean(xs) if xs else None
def compare(rows,kind):
    out={}
    for split in ('train','wrapper','novel'):
        v=[r for r in rows if r['split']==split];by={r['key']:r for r in v};pairs=[]
        for r in v:
            _,i,swap,k=r['key'].split('-')
            if kind=='assignment_swap':
                if swap!='0':continue
                peer=f'{split}-{i}-1-{k}'
            else:
                if k!='0':continue
                peer=f'{split}-{i}-{swap}-1'
            s=by[peer];assert r['target']!=s['target'];x,y=r['steps'][0],s['steps'][0]
            pair={'a':r['key'],'b':s['key'],'query_cosine':cosine(r['query_vec'],s['query_vec']),'feature_cosine':cosine(x['feature'],y['feature']) if x['event'] and y['event'] else None,'both_eventful':x['event'] and y['event'],'different_predictions':x['pred']!=y['pred'] if x['event'] and y['event'] else None,'both_correct':x['pred']==r['target'] and y['pred']==s['target']}
            pairs.append(pair)
        out[split]={'pairs':len(pairs),'mean_query_cosine':mean([q['query_cosine'] for q in pairs if q['query_cosine'] is not None]),'mean_feature_cosine_joint_events':mean([q['feature_cosine'] for q in pairs if q['feature_cosine'] is not None]),'joint_event_pairs':sum(q['both_eventful'] for q in pairs),'different_predictions_joint_events':sum(q['different_predictions'] is True for q in pairs),'both_correct':sum(q['both_correct'] for q in pairs),'rows':pairs}
    return out
result={}
for f in a.receipts:
    raw=gzip.decompress(f.read_bytes()) if f.suffix=='.gz' else f.read_bytes();data={r['stage']:r for r in map(json.loads,raw.splitlines())}; d={'start':data['start'],'complete':'summary' in data,'summary':data.get('summary')}
    for phase in ('teacher_before','teacher_after'):
        if phase in data:d[phase]={kind:compare(data[phase]['rows'],kind) for kind in ('assignment_swap','question_swap')}
    if 'teacher_before' in data:
        d['exact_first_feature_collisions']={}
        for split in ('train','wrapper','novel'):
            v=[r for r in data['teacher_before']['rows'] if r['split']==split]
            groups=collections.defaultdict(list)
            for r in v:
                if r['steps'][0]['event']:groups[r['steps'][0]['feature_sha']].append(r)
            conflicts=[];ceiling=0
            for sha,rs in groups.items():
                assert all(x['steps'][0]['feature']==rs[0]['steps'][0]['feature'] for x in rs)
                counts=collections.Counter(x['target'] for x in rs);ceiling+=max(counts.values())
                if len(counts)>1:conflicts.append({'feature_sha':sha,'cases':[x['key'] for x in rs],'targets':[x['target'] for x in rs]})
            d['exact_first_feature_collisions'][split]={'attempts':len(v),'eventful':sum(r['steps'][0]['event'] for r in v),'unique_features':len(groups),'conflicting_feature_groups':conflicts,'deterministic_feature_only_ceiling_correct':ceiling}
    if 'teacher_before' in data and 'teacher_after' in data:
        b,aft=data['teacher_before']['rows'],data['teacher_after']['rows'];assert [r['key'] for r in b]==[r['key'] for r in aft]
        d['first_feature_sha_matches_after_W_only_fit']=sum(r['steps'][0]['feature_sha']==s['steps'][0]['feature_sha'] for r,s in zip(b,aft));d['first_feature_count']=len(b)
    if 'free_after' in data:
        d['free_after_first_token_distribution']={split:dict(collections.Counter((r['committed_ids'][0] if r['committed_ids'] else 'none') for r in data['free_after']['rows'] if r['split']==split)) for split in ('train','wrapper','novel')}
    result[f.name]=d
print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))
