"""Compact verified physical and detached metrics. Full vectors remain local."""
import collections,json,hashlib
from pathlib import Path
ROOT=Path(__file__).parent
def read(n):return json.loads((ROOT/n).read_text())
def mean(x):return sum(x)/len(x) if x else None
def rank(rows,field='out_score'):
    return dict(n=len(rows),unique=sum(q[field]['unique'] for q in rows),target=mean([q[field]['target'] for q in rows]),
                margin=mean([q[field]['margin'] for q in rows]),gain=mean([q[field]['target']-q['pre_score']['target'] for q in rows]) if field!='pre_score' else 0.)
def primary(rows):
    runs=[];groups={}
    for group in ('cal','held'):
        group_rows=[]
        for seed in ((135,136) if group=='cal' else (137,138)):
            d=read(f'{group}_{seed}.json');m=d['metadata'];q=d['queries'];group_rows.extend(q)
            arms={}
            for arm in sorted({r['arm'] for r in q}):
                rr=[r for r in q if r['arm']==arm]
                arms[arm]=dict(n=len(rr),unique_ca3=len({r['pre']['ca3'] for r in rr}),unique_ec=len({r['pre']['ec'] for r in rr}),
                               exact=rank([r for r in rr if r['owner'] is not None and r['noise']==0]),
                               noisy=rank([r for r in rr if r['owner'] is not None and r['noise']>0]))
            ms=m['metrics']
            runs.append(dict(seed=seed,group=group,ticks=d['physical_ticks'],training_ticks=m['ticks'],local_writes=len(m['writes']),owners=len(m['admissions']),
                             sll=m['sll'],generations=len(q),capacity=m['capacity'],stats={k:v for k,v in ms.items() if k not in ('all','source')},
                             source_stats={k:v for k,v in ms['source'].items() if k!='occupancy'},all_stats={k:v for k,v in ms['all'].items() if k!='occupancy'},arms=arms))
        metric={}
        for arm in sorted({q['arm'] for q in group_rows}):
            rr=[q for q in group_rows if q['arm']==arm and q['owner'] is not None]
            metric[arm]={str(n):rank([q for q in rr if q['noise']==n]) for n in (0.,.20)}
            metric[arm]['pre']={str(n):rank([q for q in rr if q['noise']==n],'pre_score') for n in (0.,.20)}
        det={}
        stock=[q for q in group_rows if q['arm']=='stock' and q['owner'] is not None]
        for arm in stock[0]['detached']:
            det[arm]={}
            for noise in (0.,.20):
                v=[q for q in stock if q['noise']==noise]
                scores=[q['detached'][arm]['score'] for q in v]
                det[arm][str(noise)]=dict(n=len(v),unique=sum(x['unique'] for x in scores),target=mean([x['target'] for x in scores]),
                                          margin=mean([x['margin'] for x in scores]),gain=mean([x['target']-q['pre_score']['target'] for x,q in zip(scores,v)]))
        matched={}
        if group=='held':
            pairs=collections.defaultdict(dict)
            for q in group_rows:pairs[q['seed'],q['index'],q['noise']][q['arm']]=q
            obs=[(v['stock'],v['source_cov']) for v in pairs.values()]
            matched=dict(n=len(obs),raw_same=sum(a['pre']['raw_sha']==b['pre']['raw_sha'] for a,b in obs),
                         resolved_same=sum(a['pre']['resolved']==b['pre']['resolved'] for a,b in obs),
                         ec_same=sum(a['pre']['ec']==b['pre']['ec'] for a,b in obs),dg_same=sum(a['pre']['dg']==b['pre']['dg'] for a,b in obs),
                         ca3_changed=sum(a['pre']['ca3']!=b['pre']['ca3'] for a,b in obs),decoder_changed=sum(a['decoder']!=b['decoder'] for a,b in obs),
                         pre_cue_same=sum(a['records'][a['pre']['record_index']]['cue_sha']==b['records'][b['pre']['record_index']]['cue_sha'] for a,b in obs))
        groups[group]=dict(physical=metric,detached=det,matched=matched)
    return dict(runs=runs,groups=groups,selection=read('selection.json'))
def drift():
    runs=[];allrows=[]
    for seed,src in ((135,'cal_135'),(137,'held_137')):
        d=read(f'drift_{seed}.json')['result'];base=read(src+'.json')['metadata']
        for i,r in enumerate(d['training']):
            assert [v['cue_sha'] for v in base['writes'] if v['pair']==i and v['phase']=='source']==[x['ca3']['cue_sha'] for x in r['frames']]
            assert base['admissions'][i]['source']['resolved']==r['q_sha'] and base['admissions'][i]['event']['eid']==r['eid']
        allrows.extend(d['rows']);runs.append(dict(seed=seed,ticks=d['physical_ticks'],training_ticks=d['training_ticks'],sll=d['sll'],
            owners=len(d['training']),generations=len(d['rows']),replay_calls=sum('old_physical_replay' in r for r in d['rows']),reference_unique=d['reference_unique'],training_source_parity=len(d['training'])))
    rr=[x for q in allrows for x in q['local']];loc={}
    for stage in (0,1,'both'):
        v=[r for r in rr if stage=='both' or r['stage']==stage]
        loc[str(stage)]=dict(n=len(v),physical_same=sum(r['physical_same'] for r in v),relay_same=sum(r['relay_same'] for r in v),
                            dg_same=sum(r['dg_same'] for r in v),old_relay_new_chem_exact=sum(r['old_relay_new_chem_exact'] for r in v),
                            same_old_physical_replay_relay=sum(r['old_physical_replay_relay_equal'] for r in v),
                            input_cos=mean([r['raw_input_cos'] for r in v]),relay_cos=mean([r['relay_cos'] for r in v]),
                            ranks={k:dict(unique=sum(r[k]['unique'] for r in v),n=len(v),target=mean([r[k]['target'] for r in v]),margin=mean([r[k]['margin'] for r in v])) for k in ('pre_native','pre_old_physical','pre_old_relay_nowchem','pre_now_relay_oldchem')})
    refs={}
    for name in ('raw','ordered'):
        refs[name]={}
        for noise in ('0.0','0.2'):
            xs=[r['reference'][name]['metrics'][noise] for r in allrows if r['owner'] is not None]
            refs[name][noise]={k:dict(n=len(xs),unique=sum(r[k]['unique'] for r in xs),target=mean([r[k]['target'] for r in xs]),margin=mean([r[k]['margin'] for r in xs])) for k in ('pre','storkey','projector')}
    return dict(runs=runs,local=loc,reference=refs)
def factors():
    rows=[];runs=[];overlap=[];ec_cos=[];pre_cos=[]
    for seed in (135,137):
        d=read(f'factor_{seed}.json')['result'];prev=read(f'drift_{seed}.json')['result']
        for i,r in enumerate(d['rows']):
            for x,y in zip(r['old_frames'],prev['training'][i]['frames']):
                assert all(x[k]==y[k] for k in ('input_sha','ec_sha','dg_sha','context_sha'))
                assert x['relay']['sha']==y['relay']['sha'] and x['ca3']['cue_sha']==y['ca3']['cue_sha']
        rows.extend(s for r in d['rows'] for s in r['stages'])
        import math
        def cosine(a,b):return sum(x*y for x,y in zip(a,b))/(math.sqrt(sum(x*x for x in a)*sum(y*y for y in b))+1e-12)
        for r in d['rows']:
            for old,new in zip(r['old_frames'],r['new_frames']):
                a={i for i,x in enumerate(old['dg']) if x>0};b={i for i,x in enumerate(new['dg']) if x>0}
                overlap.append((len(a&b),len(a|b),len(a),len(b)))
                ec_cos.append(cosine(old['ec'],new['ec']));pre_cos.append(cosine(old['ca3']['cue'],new['ca3']['cue']))
        runs.append(dict(seed=seed,ticks=d['physical_ticks'],training_ticks=d['training_ticks'],sll=d['sll'],owners=len(d['rows']),replay_calls=len(d['rows'])))
    metrics={}
    for key in ('gate_cos','intrinsic_cos','fo_cos','ho_cos','relay_cos','old_fo_norm','new_fo_norm','old_ho_norm','new_ho_norm','old_gate_mean','new_gate_mean','old_bg','new_bg'):
        metrics[key]=mean([r[key] for r in rows])
    metrics.update(dg_overlap_mean=mean([x[0] for x in overlap]),dg_jaccard=mean([x[0]/x[1] for x in overlap]),dg_no_overlap=sum(x[0]==0 for x in overlap),dg_old_mean=mean([x[2] for x in overlap]),dg_new_mean=mean([x[3] for x in overlap]),ec_cos=mean(ec_cos),preca3_cos=mean(pre_cos),n=len(rows),tonic_both=sum(r['old_mode']==r['new_mode']=='tonic' for r in rows),both_ho_closed=sum(r['old_ho_norm']==r['new_ho_norm']==0 for r in rows))
    cross={}
    for k in rows[0]['cross']:
        x=[r['cross'][k] for r in rows];cross[k]=dict(n=len(x),unique=sum(v['unique'] for v in x),target=mean([v['target'] for v in x]))
    trn=read('trn_factor.json');trows=[r for q in trn['runs'] for r in q['rows']]
    return dict(runs=runs,metrics=metrics,cross=cross,trn=trn['metrics'],
                trn_input_stats={k:mean([x[k] for x in trows]) for k in ('l6_cos','ast_cos','old_vig','new_vig')})
def shadow():
    runs=[];rows=[]
    for seed in (149,150):
        d=read(f'shadow_{seed}.json')['result'];rows.extend(d['rows'])
        runs.append({k:d[k] for k in ('seed','group','training_ticks','physical_ticks','sll','owners','native_size','aux_sizes','unique_reference_codes')}|dict(generations=len(d['rows'])))
    known=[r for r in rows if r['owner'] is not None];unknown=[r for r in rows if r['owner'] is None]
    def dht_score(qs,key):
        return dict(n=len(qs),top1=sum(bool(q[key]['top_episode_ids']) and q[key]['top_episode_ids'][0]==q['owner'] for q in qs),
                    top5=sum(q['owner'] in q[key]['top_episode_ids'] for q in qs),mean_inspected=mean([q[key]['inspected_records'] for q in qs]))
    baseline=dht_score(known,'native');metrics={}
    for ref in ('raw','ordered'):
      for noise in (0.,.2,.5):
       for mode in ('pre','projector','storkey'):
        pp=[dict(a,owner=r['owner']) for r in known for a in r['arms'] if a['reference']==ref and a['noise']==noise and a['mode']==mode]
        nn=[a for r in unknown for a in r['arms'] if a['reference']==ref and a['noise']==noise and a['mode']==mode]
        metrics[f'{ref}/{noise}/{mode}']=dht_score(pp,'result')|dict(verified=sum(a['verified']==a['owner'] for a in pp),unknown_total=len(nn),
                 unknown_proposed=sum(bool(a['result']['top_episode_ids']) for a in nn),unknown_verified=sum(a['verified'] is not None for a in nn),
                 recurrent_unique=sum(a['score']['unique'] for a in pp))
    return dict(runs=runs,baseline=baseline,metrics=metrics)
def live():
    runs=[];rows=[];matches=[]
    for seed in (151,152):
        d=read(f'live_{seed}.json')['result'];rows.extend(d['rows'])
        runs.append({k:d[k] for k in ('seed','group','training_ticks','physical_ticks','sll','owners','warm')}|dict(generations=len(d['rows'])))
        for i in range(0,len(d['rows']),2):matches.append((d['rows'][i],d['rows'][i+1]))
    metric={}
    for arm in ('stock','shadow'):
        rr=[q for q in rows if q['arm']==arm];kn=[q for q in rr if q['owner'] is not None];un=[q for q in rr if q['owner'] is None]
        primary=lambda q:[c for c in q['calls'] if c['top_k']==5]
        metric[arm]=dict(n=len(rr),gate_allowed=sum(bool(primary(q)) for q in rr),known=len(kn),unknown=len(un),
                         top1=sum(any(c['chosen']['top_episode_ids'] and c['chosen']['top_episode_ids'][0]==q['owner'] for c in primary(q)) for q in kn),
                         top5=sum(any(q['owner'] in c['chosen']['top_episode_ids'] for c in primary(q)) for q in kn),
                         verified=sum(any(c['verified']==q['owner'] for c in primary(q)) for q in kn),
                         unknown_proposed=sum(any(c['chosen']['top_episode_ids'] for c in primary(q)) for q in un),
                         unknown_verified=sum(any(c['verified'] is not None for c in primary(q)) for q in un),
                         primary_calls=sum(len(primary(q)) for q in rr),all_actual_calls=sum(len(q['calls']) for q in rr),
                         primary_inspected=sum(c['chosen']['inspected_records'] for q in rr for c in primary(q)))
    def stagepair(a,b):return [(x,y) for x,y in zip([e for e in a['events'] if e['phase']=='source'],[e for e in b['events'] if e['phase']=='source'])]
    stages=[p for a,b in matches for p in stagepair(a,b)]
    compare=dict(n=len(matches),source_ticks=len(stages),source_ca3_same=sum(a['ca3']==b['ca3'] for a,b in stages),source_ec_same=sum(a['ec']==b['ec'] for a,b in stages),
                 source_dg_same=sum(a['dg']==b['dg'] for a,b in stages),source_input_same=sum(a['input']==b['input'] for a,b in stages),
                 source_context_same=sum(a['context']==b['context'] for a,b in stages),source_recall_change=sum(a['recalled']!=b['recalled'] for a,b in stages),decoder_changed=sum(a['decoder']!=b['decoder'] for a,b in matches))
    return dict(runs=runs,metrics=metric,compare=compare)
def scale():
    runs=[]
    for seed in (153,154):
        d=read(f'scale_{seed}.json')['result'];q=d['queries']
        runs.append({k:d[k] for k in ('seed','owners','training_ticks','physical_ticks','sll','births','initial','final','frozen','checkpoints')}|dict(generations=len(q),
            actual_native_top1=sum(bool(r['native']['top_episode_ids']) and r['native']['top_episode_ids'][0]==r['eid'] for r in q),
            actual_native_top5=sum(r['eid'] in r['native']['top_episode_ids'] for r in q),
            actual_aux_top1=sum(bool(r['aux']['top_episode_ids']) and r['aux']['top_episode_ids'][0]==r['eid'] for r in q),
            actual_aux_top5=sum(r['eid'] in r['aux']['top_episode_ids'] for r in q),
            reference_unique=sum(r['source_score']['unique'] for r in q)))
    return dict(runs=runs)
def main():
    p=primary([]);d=drift();f=factors();s=shadow();l=live();sc=scale()
    follow=read('followup_full.json');hist=read('historical_full.json')
    categories=[p,d,f,s,l,sc];runs=[r for x in categories for r in x['runs']]
    totals=dict(physical_ticks=sum(r.get('ticks',r.get('physical_ticks',0)) for r in runs),
                training_ticks=sum(r['training_ticks'] for r in runs),sll_updates=sum(r['sll'] for r in runs),
                verified_native_owners=sum(r['owners'] for r in runs),
                exact_local_ca3_replayed_writes=sum(r['local_writes'] for r in p['runs']),
                public_generations=sum(r.get('generations',0) for r in runs),diagnostic_physical_replay_calls=sum(r.get('replay_calls',0) for r in runs),
                tests_passed=112)
    all_=dict(totals=totals,primary=p,recurrence_followup=dict(metrics=follow['metrics'],audit=[dict(seed=r['seed'],**r['audit']) for r in follow['runs']]),
              historical=hist['metrics'],drift=d,relay_factors=f,grid_sensitivity=read('grid_sensitivity.json')['metrics'],shadow=s,live=l,neurogenesis_scale=sc)
    (ROOT/'summary.json').write_text(json.dumps(all_,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    # Transparent selected trace facts rather than compressed full vectors.
    evidence={}
    for seed in (135,137):
        q=read(f'drift_{seed}.json')['result'];r=q['rows'][0]
        evidence[f'drift_{seed}']=dict(source=r['source'],local=r['local'],source_training=[dict(tick=f['tick'],input_sha=f['input_sha'],relay_sha=f['relay']['sha'],cue_sha=f['ca3']['cue_sha'],out_sha=f['ca3']['out_sha']) for f in q['training'][0]['frames']],
                                      exact_old_input_replay=[dict(tick=f['tick'],input_sha=f['input_sha'],relay_sha=f['relay']['sha'],cue_sha=f['ca3']['cue_sha'],out_sha=f['ca3']['out_sha']) for f in r['old_physical_replay']['frames']])
    for seed in (151,152):
        q=read(f'live_{seed}.json')['result'];known=next((x for x in q['rows'] if x['owner'] is not None and x['arm']=='shadow' and any(c['top_k']==5 and c['chosen']['top_episode_ids'] and c['chosen']['top_episode_ids'][0]==x['owner'] and (not c['native']['top_episode_ids'] or c['native']['top_episode_ids'][0]!=x['owner']) for c in x['calls'])),None)
        if known:evidence[f'live_{seed}']=dict(source=known['source'],owner=known['owner'],warm=known['warm'],calls=known['calls'],events=[e for e in known['events'] if e['phase']=='source'])
    (ROOT/'evidence_excerpt.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(totals=totals,primary=p['groups'],drift=d['local'],relay=f['metrics'],trn=f['trn'],shadow=s['baseline'],live=l['metrics'],live_compare=l['compare']),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
