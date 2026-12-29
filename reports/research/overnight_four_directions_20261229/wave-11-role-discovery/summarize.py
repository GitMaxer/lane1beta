"""Summarize measured real wrapper receipts, never infer missing observations."""
import collections,json,hashlib
from pathlib import Path
from merge_policy import explicit_priority
ROOT=Path(__file__).parent
FILES=['receipt.json','heldout_receipt.json','cross_base_native.json','cross_heldout_consistent.json','priority_receipt.json']
def load(n):return json.loads((ROOT/n).read_text())
def norm(m):return {k.casefold():v.casefold() for k,v in m.items()}
def compare(rows,a,b):
    pairs={}
    for r in rows:pairs.setdefault((r['seed'],r['index']),{})[r['arm']]=r
    p=[(x[a],x[b]) for x in pairs.values() if a in x and b in x]
    changed=[(l,r) for l,r in p if l['rewrites'][0]['result']!=r['rewrites'][0]['result']]
    assert all(l['before']==r['before'] and l['query']['raw_sha']==r['query']['raw_sha'] for l,r in p)
    def cnt(xs):
        return dict(n=len(xs),resolved=sum(l['query']['resolved_sha']!=r['query']['resolved_sha'] for l,r in xs),
                    **{k:sum(l['query']['hashes'][i]!=r['query']['hashes'][i] for l,r in xs) for i,k in enumerate(('ec','dg','ca3','context'))},
                    decoder=sum(l['decoder']!=r['decoder'] for l,r in xs))
    return {'matched':cnt(p),'rewrite_changed':cnt(changed)}
def identity(rows):
    by=collections.defaultdict(dict)
    for r in rows:
        if r['kind'] in ('supported','known'):
            by[r['seed'],r['family'],r['arm']][r['kind']]=r
    result={}
    for arm in sorted({r['arm'] for r in rows}):
        p=[(x['supported'],x['known']) for k,x in by.items() if k[2]==arm and set(x)=={'supported','known'}]
        result[arm]={'pairs':len(p),'raw_distinct':sum(l['query']['raw_sha']!=r['query']['raw_sha'] for l,r in p),
                     'resolved_distinct':sum(l['query']['resolved_sha']!=r['query']['resolved_sha'] for l,r in p),
                     'same_rewrite':sum(l['rewrites'][0]['result']==r['rewrites'][0]['result'] for l,r in p),
                     **{k+'_distinct':sum(l['query']['hashes'][i]!=r['query']['hashes'][i] for l,r in p) for i,k in enumerate(('ec','dg','ca3','context'))}}
    return result
def experiment(n):
    x=load(n);runs=x['runs'];r=[i for run in runs for i in run['queries']]
    training=[i for run in runs for i in run['training']]
    ctr=collections.Counter()
    for t in training:ctr.update(t['module_updates'])
    arms={}
    for arm in sorted({i['arm'] for i in r}):
        rr=[i for i in r if i['arm']==arm];pos=[i for i in rr if i['kind']=='supported'];neg=[i for i in rr if i['kind']!='supported']
        kinds={}
        for kind in sorted({i['kind'] for i in rr}):
            k=[i for i in rr if i['kind']==kind]
            kinds[kind]={'n':len(k),'exact':sum(i['applied']==i['expected'] for i in k),'normalized':sum(norm(i['applied'])==norm(i['expected']) for i in k),
                         'nonempty':sum(bool(i['applied']) for i in k),'rewritten':sum(i['rewrites'][0]['result']!=i['source'] for i in k)}
        arms[arm]=dict(n=len(rr),positive_total=len(pos),positive_exact=sum(i['applied']==i['expected'] for i in pos),
                       positive_normalized=sum(norm(i['applied'])==norm(i['expected']) for i in pos),
                       positive_canonical_rewrite=sum(i['rewrites'][0]['result']==i['receipt']['canonical'] for i in pos),
                       negative_total=len(neg),negative_nonempty=sum(bool(i['applied']) for i in neg),
                       negatives_rewritten=sum(i['rewrites'][0]['result']!=i['source'] for i in neg),by_kind=kinds)
    stock=[i for i in r if i['arm']=='stock']
    global_without_explicit=[i for i in stock if not i['native_discovery'] and i['applied']]
    duplicate=[i for i in stock if len({v.casefold() for v in i['applied'].values()})<len(i['applied'])]
    conflict=[i for i in duplicate if len(i['expected'])==1 and i['rewrites'][0]['result']!=i['receipt']['canonical']]
    assert all(explicit_priority(i['native_implicit'],{k:v[0] for k,v in i['native_discovery'].items()})==i['applied'] for i in r if i['arm']=='priority')
    assert all(i['applied']==i['receipt']['bindings'] and i['applied']==i['expected'] for i in r if i['arm']=='guard')
    distinct=[]
    for seed in sorted({i['seed'] for i in r}):
        for arm in sorted({i['arm'] for i in r}):
            rs=[i for i in r if i['seed']==seed and i['arm']==arm]
            if rs:distinct.append(dict(seed=seed,arm=arm,n=len(rs),raw=len({i['query']['raw_sha'] for i in rs}),resolved=len({i['query']['resolved_sha'] for i in rs}),**{k:len({v['query']['hashes'][idx] for v in rs}) for idx,k in enumerate(('ec','dg','ca3','context'))}))
    return dict(seeds=[i['seed'] for i in runs],fixture=runs[0].get('fixture','base'),mode=runs[0].get('mode','consistent'),real_joint_pair_calls=len(training),
                status_counts=dict(collections.Counter(i['status'] for i in training)),ontology_calls=sum(len(i['observed']) for i in training),
                native_module_updates=dict(ctr),sll_updates=sum(i['sll_delta'] for i in training),training_ticks=sum(i['training_ticks'] for i in runs),
                generation_calls=len(r),generation_ticks=sum(i['physical_ticks'] for i in r),physical_ticks=x['physical_ticks'],
                arms=arms,global_without_explicit=len(global_without_explicit),duplicate_filler_claims=len(duplicate),
                wrong_canonical_due_to_duplicate=len(conflict),matched_stock_guard=compare(r,'stock','guard'),
                matched_stock_explicit=compare(r,'stock','explicit_only'),matched_stock_priority=compare(r,'stock','priority'),
                identity=identity(r),distinct_physical_codes=distinct,alias_stats=x['aliases'])
def matched_mode(a,b,seed):
    aa=next(r for r in load(a)['runs'] if r['seed']==seed);bb=next(r for r in load(b)['runs'] if r['seed']==seed)
    assert aa['training']==bb['training'] and aa['ledger_sha256']==bb['ledger_sha256'] and aa['final_map']==bb['final_map']
    ra={ (r['index'],r['arm']):r for r in aa['queries']};rb={ (r['index'],r['arm']):r for r in bb['queries']}
    k=sorted(set(ra)&set(rb));assert all(ra[x]['query']['raw_sha']==rb[x]['query']['raw_sha'] and ra[x]['applied']==rb[x]['applied'] for x in k)
    return dict(seed=seed,matched_queries=len(k),same_training_receipts=True,consistent=identity(aa['queries']),native=identity(bb['queries']))
def excerpt():
    out=[]
    for n in ('receipt.json','heldout_receipt.json','priority_receipt.json'):
        x=load(n);run=x['runs'][0]
        if n=='receipt.json':families={('ordinary','unrelated'),('prefix','supported'),('short','supported'),('cjk','supported'),('ambiguity','ambiguous'),('homonymA','supported'),('russian','reversed_local_order')}
        elif n=='heldout_receipt.json':families={('arabic','supported'),('german','supported'),('german','negated'),('two_centers','ambiguous'),('transferA','supported')}
        else:families={('homonymA','supported'),('ordinary','unrelated')}
        for r in run['queries']:
            if (r['family'],r['kind']) not in families:continue
            out.append(dict(file=n,seed=r['seed'],family=r['family'],kind=r['kind'],source=r['source'],arm=r['arm'],expected=r['expected'],
                            native_discovery=r['native_discovery'],native_implicit=r['native_implicit'],applied=r['applied'],
                            rewrite=r['rewrites'][0],query=r['query'],before=r['before'],after=r['after'],reason=r['receipt']['reason'],
                            witnesses=r['receipt']['witnesses'],decoder=r['decoder']))
    return out
def main():
    exp={n:experiment(n) for n in FILES}
    adm=load('admission.json');ev=load('eviction.json')
    tot=dict(physical_ticks=sum(e['physical_ticks'] for e in exp.values())+adm['physical_ticks']+ev['physical_ticks'],
             actual_joint_pair_calls=sum(e['real_joint_pair_calls'] for e in exp.values())+sum(bool(r['pair_statuses']) and r['scope']=='joint' for r in adm['rows'])+sum(len(r['train']) for r in ev['runs']),
             sll_updates=sum(e['sll_updates'] for e in exp.values())+sum(r['sll_updates'] for r in adm['rows'])+sum(r['sll_updates'] for r in ev['runs']),
             generation_calls=sum(e['generation_calls'] for e in exp.values())+sum(len(r['query']) for r in ev['runs']),
             ontology_admissions=sum(e['ontology_calls'] for e in exp.values())+sum(len(r['registered']) for r in adm['rows'])+sum(len(r['train']) for r in ev['runs']))
    result=dict(experiments=exp,totals=tot,admission=adm,
                eviction=dict(physical_ticks=ev['physical_ticks'],runs=[dict(seed=r['seed'],last_schema=r['train'][-1]['schemas'],last_map=r['train'][-1]['map'],query=r['query'],stale_rejected=r['stale_rejected']) for r in ev['runs']]),
                matched_modes=[matched_mode('receipt.json','cross_base_native.json',135),matched_mode('cross_heldout_consistent.json','heldout_receipt.json',137)])
    (ROOT/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (ROOT/'evidence_excerpt.json').write_text(json.dumps(excerpt(),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'totals':tot,'experiments':{k:{'physical_ticks':v['physical_ticks'],'sll':v['sll_updates'],'arms':{a:{kk:vv for kk,vv in m.items() if kk!='by_kind'} for a,m in v['arms'].items()},'global_without_explicit':v['global_without_explicit'],'duplicate_claims':v['duplicate_filler_claims'],'wrong_canonical':v['wrong_canonical_due_to_duplicate'],'identity':v['identity'],'stock_guard':v['matched_stock_guard']} for k,v in exp.items()},'matched_modes':result['matched_modes']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
