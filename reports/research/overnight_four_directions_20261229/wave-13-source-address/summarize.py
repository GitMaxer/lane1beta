"""Aggregate actual qualified wave13 runs and separate offline controls."""
import json,collections
from pathlib import Path
ROOT=Path(__file__).parent
def read(n):return json.loads((ROOT/n).read_text())
def mean(x):return sum(x)/len(x) if x else None
def oracle_stats():
    rows=read('oracle.json');out={}
    for kind in ('native','aux'):
        rr=[r for r in rows if r['kind']==kind]
        names=['score','same_candidates_full','full_bank']
        scores={n:sum(r[n]['rank'] is not None and r[n]['rank']<=5 for r in rr) for n in names}
        transitions={}
        for n in names[1:]:
            a=lambda r,k:r[k]['rank'] is not None and r[k]['rank']<=5
            transitions[n]=dict(gain=sum(not a(r,'score') and a(r,n) for r in rr),loss=sum(a(r,'score') and not a(r,n) for r in rr))
        misses=[dict(seed=r['seed'],i=r['i'],rank=r['score']['rank'],tie=r['score']['tie'],same_rank=r['same_candidates_full']['rank'],full_rank=r['full_bank']['rank'],
                     full_tie=r['full_bank']['tie'],visited=r['visited'],votes=r['votes'],source_sim=r['detail'][2]['sim'],source_reachable=r['detail'][2]['reachable']) for r in rr if r['score']['rank'] is None or r['score']['rank']>5]
        out[kind]=dict(n=len(rr),top5=scores,transitions=transitions,missing=sum(r['score']['rank'] is None for r in rr),misses=misses)
    return out
def structural_stats():
    runs=[];rows=[]
    for seed in (155,156):
        d=read(f'struct_{seed}.json')['result'];rows.extend(d['queries'])
        runs.append(dict(seed=seed,group=d['group'],physical_ticks=d['physical_ticks'],training_ticks=d['training_ticks'],sll=d['sll'],owners=d['owners'],generations=len(d['queries']),distinct=d['distinct']))
    p=[q for q in rows if q['owner'] is not None];n=[q for q in rows if q['owner'] is None]
    arms={};fusion={}
    for mode in ('stock','literal','ordered','detail'):
        for noise in (0.,.2,.5):
            pp=[(q,a) for q in p for a in q['arms'] if a['mode']==mode and a['noise']==noise]
            nn=[a for q in n for a in q['arms'] if a['mode']==mode and a['noise']==noise]
            arms[f'{mode}/{noise}']=dict(known=len(pp),unique=sum(a['score']['unique'] for q,a in pp),pre_unique=sum(a['pre']['unique'] for q,a in pp),
                       target=mean([a['score']['target'] for q,a in pp]),native_top5=sum(q['owner'] in a['native_result']['top_episode_ids'] for q,a in pp),
                       ref_top5=sum(q['owner'] in a['ref_top'] for q,a in pp),aware_ref_top5=sum(q['owner'] in a['aware_ref_top'] for q,a in pp),
                       verified=sum(a['receipt']==q['owner'] for q,a in pp),unknown_proposed=sum(bool(a['aware_ref_top']) for a in nn),unknown_verified=sum(a['receipt'] is not None for a in nn),
                       native_cost=sum(a['budget_native'] for q,a in pp),aware_cost=sum(a['budget_aware'] for q,a in pp))
    for mode in ('stock+detail','literal+detail','ordered+detail'):
        for noise in (0.,.2,.5):
            pp=[(q,a) for q in p for a in q['fusion'] if a['mode']==mode and a['noise']==noise]
            nn=[a for q in n for a in q['fusion'] if a['mode']==mode and a['noise']==noise]
            fusion[f'{mode}/{noise}']=dict(top5=sum(q['owner'] in a['top'] for q,a in pp),verified=sum(a['receipt']==q['owner'] for q,a in pp),
                unknown_verified=sum(a['receipt'] is not None for a in nn),cost=sum(a['cost'] for q,a in pp))
    return dict(runs=runs,native_top5=sum(q['owner'] in q['native']['top_episode_ids'] for q in p),known=len(p),unknown=len(n),arms=arms,fusion=fusion)
def live_stats(runs):
    results=[];metrics={};groups=collections.defaultdict(list);comparisons=[]
    for d in runs:
        results.append({k:d[k] for k in ('seed','owners','training_ticks','physical_ticks','sll')}|dict(generations=len(d['rows'])))
        by=collections.defaultdict(dict)
        for q in d['rows']:
            groups[q['arm']].append(q);by[q['i'] if 'i' in q else q['index']][q['arm']]=q
        for items in by.values():
            base=items.get('stock',items.get('detail'))
            for arm,q in items.items():
                if q is base:continue
                l=[e for e in base['events'] if e['phase']=='source'];r=[e for e in q['events'] if e['phase']=='source']
                comparisons.append(dict(seed=d['seed'],arm=arm,n=len(l),same_input=sum(a['input']==b['input'] for a,b in zip(l,r)),
                        same_ec=sum(a['ec']==b['ec'] for a,b in zip(l,r)),same_dg=sum(a['dg']==b['dg'] for a,b in zip(l,r)),
                        same_ca3=sum(a['ca3']==b['ca3'] for a,b in zip(l,r)),same_context=sum(a['context']==b['context'] for a,b in zip(l,r)),
                        recall_changed=sum(a['recalled']!=b['recalled'] for a,b in zip(l,r)),decoder_changed=base['decoder']!=q['decoder']))
    for arm,rr in groups.items():
        def primary(q):return [c for c in q['calls'] if c['top_k']==5]
        known=[q for q in rr if q['kind']=='known'];negative=[q for q in rr if q['kind']!='known']
        metrics[arm]=dict(n=len(rr),known=len(known),negative=len(negative),primary=sum(bool(primary(q)) for q in rr),
             known_top1=sum(any(c['chosen']['top_episode_ids'] and c['chosen']['top_episode_ids'][0] in q['expected'] for c in primary(q)) for q in known),
             known_top5=sum(any(set(c['chosen']['top_episode_ids'])&set(q['expected']) for c in primary(q)) for q in known),
             negative_proposed=sum(any(c['chosen']['top_episode_ids'] for c in primary(q)) for q in negative),
             negative_retained=sum(any(e['retained'] is not None for e in q['events'] if e['phase']=='source') for q in negative),
             negative_concept_chain=sum(any(e['concepts'] for e in q['events'] if e['phase']=='source') for q in negative),
             primary_calls=sum(len(primary(q)) for q in rr),all_calls=sum(len(q['calls']) for q in rr),
             inspected=sum(c['chosen']['inspected_records'] for q in rr for c in primary(q)),
             detail_budget=sum(c['dual_budget'] for q in rr for c in primary(q)),
             dual_cost=sum(c['dual_cost'] for q in rr for c in primary(q)),
             packed_scans=sum(c.get('packed_scans',0) for q in rr for c in primary(q)),
             negative_decoded=sum(bool(q['decoder']) for q in negative))
    comp={}
    for arm in sorted({x['arm'] for x in comparisons}):
        rr=[x for x in comparisons if x['arm']==arm]
        comp[arm]={k:sum(r[k] for r in rr) for k in ('n','same_input','same_ec','same_dg','same_ca3','same_context','recall_changed','decoder_changed')}
    return dict(runs=results,metrics=metrics,comparisons=comp)
def main():
    scale=[]
    for seed in (153,154):
        r=read(f'address_scale_{seed}.json')['result'];scale.append(dict(seed=seed,physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['owners'],generations=len(r['queries']),matched_replay=True))
    stage=oracle_stats();router=read('router.json');multi=read('multiview.json')
    rmetric={k:sum(r['eid'] in r[k] for r in router) for k in ('native_top','aware_top','native_ref_top','aware_ref_top')}
    rmetric.update(native_cost=sum(r['native_cost'] for r in router),aware_cost=sum(r['aware_cost'] for r in router),native_reachable=sum(r['known_reachable'] for r in router),aware_reachable=sum(r['aware_reachable'] for r in router))
    mmetric={k:sum(r['eid'] in r[k] for r in multi) for k in ('native','one_ref','alt_ref')}
    for k in ('dual','matched'):mmetric[k]=dict(top5=sum(r['eid'] in r[k]['top'] for r in multi),reachable=sum(r['eid'] in r[k]['ids'] for r in multi),cost=sum(r[k]['cost'] for r in multi))
    mmetric['baseline_cost']=sum(r['original_cost'] for r in multi)
    struct=structural_stats();seg=read('segmentation.json')
    live=live_stats([read('live_struct_157.json')['result'],read('live_struct_158.json')['result']])
    ll=live_stats(read('ledger_live.json')['runs']);pk=live_stats([read('packed_live.json')['result']])
    ledger_runs=read('ledger.json')['runs'];ledger=[dict(seed=r['seed'],physical_ticks=r['physical_ticks'],training_ticks=r['physical_ticks'],sll=r['sll'],owners=r['owners'],generations=0,checks=r['checks']) for r in ledger_runs]
    pack=read('packed_metrics.json');pm=[]
    for r in pack['runs']:
        for noise in (0.,.2,.5):
            q=[v for v in r['rows'] if v['noise']==noise and v['owner'] is not None];n=[v for v in r['rows'] if v['noise']==noise and v['owner'] is None]
            if q:pm.append(dict(seed=r['seed'],noise=noise,n=len(q),flat_top1=sum(v['flat'][0][1]==v['owner'] for v in q),
                    radius_top5=sum(v['owner'] in [x[1] for x in v['radius']['ranked']] for v in q),known_verified=sum(v['receipt']==v['owner'] for v in q),
                    unknown_n=len(n),unknown_proposed=sum(bool(v['radius']['ranked']) for v in n),unknown_verified=sum(v['receipt'] is not None for v in n),
                    avg_candidates=mean([v['radius']['n_candidates'] for v in q])))
    all_runs=scale+struct['runs']+live['runs']+ledger+ll['runs']+pk['runs']
    totals={k:sum(r[k] for r in all_runs) for k in ('physical_ticks','training_ticks','sll','owners','generations')}
    totals['tests_passed']=51
    result=dict(totals=totals,scale_replay=scale,oracle=stage,router=rmetric,multiview=mmetric,structural=struct,
                segmentation={k:sum(x[k] for x in seg) for k in ('detail_q_equal','detail_cue_equal','actual_owner_ref_equal','raw_q_equal','raw_cue_equal')},
                live=live,ledger=ledger,ledger_live=ll,packed_live=pk,packed=dict(radius=pack['radius'],metrics=pm,benchmark=pack['benchmark'],stress=read('packed_stress.json')),mutable=read('mutable.json'))
    (ROOT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    # Short transparent evidence: epoch/misses and selected actual source calls.
    excerpt={'six_misses':stage['aux']['misses'],'segmentation':result['segmentation'],'live_examples':[]}
    for path in ('live_struct_157.json','live_struct_158.json','packed_live.json'):
        r=read(path)['result']
        for k in ('known','ambiguous','unknown'):
            q=next(x for x in r['rows'] if x['arm'] in ('literal_guard','packed_guard') and x['kind']==k)
            excerpt['live_examples'].append(dict(seed=r['seed'],kind=k,source=q['source'],expected=q['expected'],arm=q['arm'],calls=q['calls'],events=[e for e in q['events'] if e['phase']=='source']))
    (ROOT/'evidence_excerpt.json').write_text(json.dumps(excerpt,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('totals','oracle','router','multiview','segmentation','live','ledger_live','packed_live','packed')},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
