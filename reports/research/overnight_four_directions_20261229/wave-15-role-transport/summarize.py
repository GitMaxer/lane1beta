"""Actual matched physical route summaries, compressed numerical evidence."""
import argparse,collections,hashlib,json,math,statistics
from pathlib import Path
C=collections.Counter
ARMS=('stock','guard','memory_off','head','head_disjoint','head_gain')
def first(row):return row['distributions'][0]
def current(row):return next((x for x in row['calls'] if x['top_k']==5),None)
def positive(row):
    d=first(row);return {eid for e in d['evidence'] for ids in e['diagnostics'].get('vote_owner_episode_ids',{}).values() for eid in ids}
def head_ids(row):return {eid for e in first(row)['evidence'] for ids in e['head_ancestry'].values() for eid in ids}
def dot(a,b):return sum(x*y for x,y in zip(a,b))
def cos(a,b):
    if not a or not b:return None
    d=math.sqrt(max(0,dot(a,a)*dot(b,b)));return dot(a,b)/d if d else None
def mean(xs):return sum(xs)/len(xs) if xs else None
def armstat(rows):
    known=[r for r in rows if r['target'] is not None];neg=[r for r in rows if r['target'] is None]
    d=[first(r) for r in known]
    return dict(n=len(rows),known=len(known),negative=len(neg),known_recall=sum(r['target_owner'] in current(r)['chosen']['top_episode_ids'] for r in known if current(r)),
                wrong_recall=sum(bool(set(current(r)['chosen']['top_episode_ids'])-{r['target_owner']}) for r in known if current(r)),
                negative_recall=sum(bool(current(r)['chosen']['top_episode_ids']) for r in neg if current(r)),
                known_vote=sum(r['target_owner'] in positive(r) for r in known),wrong_vote=sum(bool(positive(r)-{r['target_owner']}) for r in known),negative_vote=sum(bool(positive(r)) for r in neg),
                head_owner=sum(r['target_owner'] in head_ids(r) for r in known),head_target_token=sum(any(r['target'] in e['head'] or str(r['target']) in e['head'] for e in first(r)['evidence']) for r in known),
                head_contains_eos=sum(any(str(50256) in e['head'] or 50256 in e['head'] for e in first(r)['evidence']) for r in known),
                head_negative=sum(bool(head_ids(r)) for r in neg),correct_first=sum(r['decoder'][:1]==[r['target']] for r in known),eos_first=sum(r['decoder'][:1]==[50256] for r in known),
                opposite_first=sum(r['decoder'][:1]==[r['opposite']] for r in known),other_first=sum(bool(r['decoder']) and r['decoder'][0] not in (r['target'],r['opposite'],50256) for r in known),
                negative_decoder=sum(bool(r['decoder']) for r in neg),preference=sum(x['target_minus_opposite']>0 for x in d),beats_eos=sum(x['target_minus_eos']>0 for x in d),
                top5=sum(x['rank']<=5 for x in d),target_rank_median=statistics.median(x['rank'] for x in d),
                target_minus_opposite_mean=mean([x['target_minus_opposite'] for x in d]),target_minus_eos_mean=mean([x['target_minus_eos'] for x in d]),
                tdr_pool_c_selected=sum(first(r)['tdr']['report'].get('pool_c_selected',0)>0 for r in known),
                target_tdr_selected=sum(r['target'] in first(r)['tdr']['report'].get('selected_tokens',[]) for r in known),
                actual_mesh_event=sum(x['fresh'] for x in d),gain_min=min(first(r)['episodic']['gain'] for r in rows),gain_max=max(first(r)['episodic']['gain'] for r in rows))
def pair_compare(rows,a,b):
    g=collections.defaultdict(dict)
    for r in rows:g[r['i']][r['arm']]=r
    out=C();opp=[];eos=[];cue_cos=[];blocks=[];head_only=[]
    for pair in g.values():
        x,y=pair[a],pair[b];u,v=first(x),first(y);out['n']+=1
        e=[e for e in x['events'] if e['phase']=='source'];f=[e for e in y['events'] if e['phase']=='source']
        assert len(e)==len(f)==2
        out['same_prep']+=sum(all(p[k]==q[k] for k in ('input','ec','dg','ca3','context','mesh')) for p,q in zip(e,f))
        out['cue_changed']+=u['episodic']['hash']!=v['episodic']['hash']
        out['pre_changed']+=u['transmit']['pre_sha']!=v['transmit']['pre_sha']
        out['post_changed']+=u['transmit']['post_sha']!=v['transmit']['post_sha']
        out['feature_changed']+=u['features']!=v['features']
        out['read_changed']+=u['read']!=v['read']
        out['logit_changed']+=u['full_logit_sha']!=v['full_logit_sha']
        out['decoder_changed']+=x['decoder']!=y['decoder']
        pd=[r['mesh'] for r in x['events'] if r['phase']=='decoder'];qd=[r['mesh'] for r in y['events'] if r['phase']=='decoder']
        out['physical_decoder_mesh_changed']+=pd!=qd
        if x['target'] is None:continue
        out['known']+=1;out['corrected']+=x['decoder'][:1]!=[x['target']] and y['decoder'][:1]==[x['target']]
        out['regressed']+=x['decoder'][:1]==[x['target']] and y['decoder'][:1]!=[x['target']]
        opp.append(v['target_minus_opposite']-u['target_minus_opposite']);eos.append(v['target_minus_eos']-u['target_minus_eos'])
        out['opposite_margin_improved']+=opp[-1]>1e-8;out['eos_margin_improved']+=eos[-1]>1e-8
        out['opposite_preference_flip_positive']+=u['target_minus_opposite']<=0 and v['target_minus_opposite']>0
        out['opposite_preference_flip_negative']+=u['target_minus_opposite']>0 and v['target_minus_opposite']<=0
        cc=cos(u['episodic']['vector'],v['episodic']['vector'])
        if cc is not None:cue_cos.append(cc)
        if head_ids(y):head_only.append((opp[-1],eos[-1]))
        blocks.append([(q[0]-q[1])-(p[0]-p[1]) for p,q in zip(u['blocks'],v['blocks'])])
    return dict(out)|dict(mean_opposite_delta=mean(opp),mean_eos_delta=mean(eos),cue_cos=mean(cue_cos),block_opposite_delta=[mean([x[j] for x in blocks]) for j in range(len(blocks[0]))] if blocks else [],
                          positive_head_n=len(head_only),positive_head_opposite_delta=mean([x[0] for x in head_only]),positive_head_eos_delta=mean([x[1] for x in head_only]))
def train_geometry(ctrl):
    obs=ctrl['training_features'];pairs=collections.defaultdict(list)
    for r in obs:pairs[r['wave'],r['i']].append(r)
    rows=[]
    for key,rs in pairs.items():
        if len(rs)!=2:continue
        a,b=rs
        if a['target']==50256 or b['target']!=50256:continue
        assert a['ids']==b['ids'];i=a['ids'].index(a['target']);e=a['ids'].index(50256);dim=len(a['ids']);feat=a['read']
        # Actual recorded W columns after content and after next EOS update evaluated
        # on the very same earlier observed input feature, no physical ticks.
        def margin(w):return sum(x*(w[k*dim+i]-w[k*dim+e]) for k,x in enumerate(feat))
        rows.append(dict(wave=key[0],i=key[1],cos=cos(a['read'],b['read']),before=margin(a['w_before']),after_content=margin(a['w_after']),
                         before_eos=margin(b['w_before']),after_eos=margin(b['w_after']),
                         content_status=a['status'],eos_status=b['status'],input_same=a['input']==b['input'],
                         blocks=[cos(a['read'][s:t],b['read'][s:t]) for s,t in ((0,64),(64,128),(128,384),(384,512),(512,len(feat)))]))
    return dict(pairs=len(rows),cos_mean=mean([x['cos'] for x in rows if x['cos'] is not None]),content_gain_mean=mean([x['after_content']-x['before'] for x in rows]),
                eos_decrement_mean=mean([x['after_eos']-x['before_eos'] for x in rows]),eos_increases_earlier_eos=sum(x['after_eos']<x['before_eos'] for x in rows),
                content_scored=sum(x['content_status']=='scored' for x in rows),eos_scored=sum(x['eos_status']=='scored' for x in rows),
                same_input=sum(x['input_same'] for x in rows),rows=rows)
def summary(r):
    q=r['queries'];arms={a:armstat([x for x in q if x['arm']==a]) for a in ARMS}
    pref={}
    for arm in ARMS:
        by=collections.defaultdict(list)
        for x in q:
            if x['arm']==arm and x['variant']=='exact':by[x['source']].append(x)
        pref[arm]=dict(pairs=len(by),both_prefer=sum(all(first(x)['target_minus_opposite']>0 for x in v) for v in by.values()),both_actual=sum(all(x['decoder'][:1]==[x['target']] for x in v) for v in by.values()))
    c=r['control'];f=r['calibration']
    return dict(seed=r['seed'],scope=r['scope'],event_mode=r.get('event_mode',False),physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],verified_owners=r['verified_owners'],
                public_calls=r['public_calls'],control_native={'passed':c['control_pass'],'waves':len(c['training'])//2,
                    'checks':[(x['wave'],[v['decision'] for v in x['rows']],[v['target_score']-v['eos_score'] for v in x['rows']]) for x in c['measurements']],
                    'training_ticks':c['training_ticks'],'sll':c['sll'],'owners':len(c['owners']),'physical_ticks':c['physical_ticks']},
                calibration={k:f[k] for k in ('accepted','observed','support','train_top1_supported','train_rank','unsupported_unchanged','physical_ticks','public_calls','teacher_calls','projection_commits') if k in f}|
                    dict(before=sum(x['correct'] for x in f['before']),after=sum(x['correct'] for x in f['after']),n=len(f['after']),before_decisions=[x['decision'] for x in f['before']],after_decisions=[x['decision'] for x in f['after']]),
                post_controls=dict(n=len(r['post_controls']),correct=sum(x['correct'] for x in r['post_controls']),decisions=[x['decision'] for x in r['post_controls']]),
                conditional_training=r['training'],arms=arms,opposite_pairs=pref,
                matched={a+'→'+b:pair_compare(q,a,b) for a,b in (('stock','guard'),('memory_off','guard'),('guard','head'),('head','head_disjoint'),('head_disjoint','head_gain'))},
                native_training_geometry=train_geometry(c))
def compare_replay(original,replay):
    a=original['measurements'];b=replay['measurements'];assert len(a)==len(b)
    result=[]
    for x,y in zip(a,b):
        for p,q in zip(x['rows'],y['rows']):
            assert p['decision']==q['decision'] and p['ticks']==q['ticks'] and p['target_score']==q['target_score'] and p['opposite_score']==q['opposite_score'] and p['eos_score']==q['eos_score']
            l,r=p['rows'][0],q['rows'][0]
            assert l['features']==r['features'] and l['input']==r['input']
            assert [l['logits'][l['ids'].index(t)] for t in r['ids']]==r['logits']
            result.append(True)
    return dict(passed=len(result),training_exact=original['training']==replay['training'])
def excerpt(r):
    rows=r['queries'];groups=collections.defaultdict(list)
    for x in rows:groups[x['i']].append(x)
    known=[v for v in groups.values() if v[0]['target'] is not None]
    interesting=[v for v in known if any(x['decoder'][:1]==[x['target']] for x in v[1:]) and v[0]['decoder'][:1]!=[v[0]['target']]]
    groups2=[(interesting or known)[0],next(v for v in groups.values() if v[0]['variant']=='ambiguous')]
    result=[]
    for v in groups2:
        t=v[0];rr=[]
        for x in v:
            d=first(x);rr.append(dict(arm=x['arm'],decoder=x['decoder'],call=current(x),logits=d['logits'],ids=d['ids'],vocab_size=d['vocab_size'],rank=d.get('rank'),
                                     margins={k:d.get(k) for k in ('target_minus_opposite','target_minus_eos')},spikes=d['spikes'],winners=d['winners'],sha=d['full_logit_sha'],
                                     head=d['episodic']['head'],cue_hash=d['episodic']['hash'],pre_sha=d['transmit']['pre_sha'],post_sha=d['transmit']['post_sha'],
                                     evidence=d['evidence'],tdr_pool_c={k:v for k,v in d['tdr']['report'].items() if k.startswith('pool_c') and k!='pool_c_retrieval'}))
        result.append(dict(seed=r['seed'],source=t['source'],history=[x['text'] for x in t['history']],target=t['target'],target_owner=t['target_owner'],variant=t['variant'],arms=rr))
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);p.add_argument('--seeds',type=int,nargs='+',default=[175,176,177,178,179]);a=p.parse_args();d=a.dir
    runs=[json.loads((d/f'live_{seed}.json').read_text())['result'] for seed in a.seeds];s=[summary(r) for r in runs]
    baselines=[json.loads((d/f'control_{seed}.json').read_text())['result'] for seed in (175,176)]
    replay={str(r['seed']):compare_replay(next(b for b in baselines if b['seed']==r['seed']),r['control']) for r in runs if r['seed'] in (175,176)}
    total=dict(physical_ticks=sum(x['physical_ticks'] for x in s+baselines),training_ticks=sum(x['training_ticks'] for x in s+baselines),
               sll=sum(x['sll'] for x in s+baselines),owners=sum(x['verified_owners'] for x in s)+sum(len(x['owners']) for x in baselines),
               public_calls=sum(x['public_calls'] for x in s)+sum(sum(len(y['rows']) for y in x['measurements']) for x in baselines),
               projection_commits=sum(x['calibration']['projection_commits'] for x in s),teacher_calls=sum(x['calibration']['teacher_calls'] for x in s))
    (d/'summary.json').write_text(json.dumps(dict(runs=s,initial_baselines=[{k:b[k] for k in ('seed','physical_ticks','training_ticks','sll','control_pass')} for b in baselines],replay=replay,total=total),ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    ex=[v for r in runs for v in excerpt(r)]
    (d/'evidence_excerpt.json').write_text(json.dumps(ex,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
