#!/usr/bin/env python3
"""G12 exploratory paired ordinary native output distribution after acquisition.

Compare actual full free answers (not target-forced score ranking). Increased
aggregate exact count or emitted code diversity is not universal role/fact
knowledge; report specific source gains/losses and emitted content bias.
"""
import argparse,collections,json
from pathlib import Path
from audit_native_v3 import iter_receipts,req,score
EOS=50256

def run(path):
    groups=collections.defaultdict(dict);terms=set();restored=set();terminal=None
    for r in iter_receipts(path):
        st=r['stage'];g=(r.get('order'),r.get('arm'))
        if st=='panel'and r.get('arm')is not None and r['expected']and r['tag']in('post-first','retention-first','post-second'):
            [score(x)for x in r['ranks']];a=r['actual'];v=dict(source=r['key'],category=r['category'],expected=r['expected'],actual=a['decision_ids'],surface=a['observed_output'],eventful=bool(r['ranks']and r['ranks'][0]['eventful']),exact=r['exact']is True,eos=bool(a['learned_eos']),first_score_sha=r['ranks'][0]['score_f32_sha256']if r['ranks']else None)
            if v['exact']:req(v['actual']==v['expected']and v['eos']and a['eventless_decisions']==0,'actual native exact answer')
            groups[(*g,r['tag'])][r['key']]=v
        elif st=='arm_terminal'and r['status']=='COMPLETE':terms.add(g)
        elif st=='arm_restored':restored.add(g)
        elif st=='terminal':terminal=r
    done=terms&restored;out={};pairs={}
    for k,x in groups.items():
        if k[:2]not in done:continue
        ex=collections.Counter();pr=collections.Counter();co=collections.Counter()
        for z in x.values():
            ex[str(z['expected'][0])]+=1;pr[str(z['actual'][0])if z['actual']and z['eventful']else'eventless_or_empty']+=1
            if z['exact']:co[str(z['actual'][0])]+=1
        out['/'.join(k)]=dict(n=len(x),expected_first_ids=dict(ex),actual_first_ids=dict(pr),actual_exact_by_first_id=dict(co),distinct_eventful_nonEOS_content=len({z['actual'][0]for z in x.values()if z['actual']and z['eventful']and z['actual'][0]!=EOS}),ordinary_exact=sum(z['exact']for z in x.values()),actual_surface_distribution=dict(collections.Counter(z['surface']for z in x.values())),rows=list(x.values()))
    for order,arm in sorted(done):
        if arm=='stock'or(order,'stock')not in done:continue
        for base in ('stock','precleanup_only','keyed_only'):
            if base==arm or (order,base)not in done or base!='stock'and arm not in ('hybrid','hybrid_route_sham'):continue
            for tag in ('post-first','retention-first','post-second'):
                x,y=groups[(order,base,tag)],groups[(order,arm,tag)];req(set(x)==set(y),'same exact known-source comparison');a={k for k in x if x[k]['exact']};b={k for k in y if y[k]['exact']}
                rec=lambda ks:[dict(source=k,base=x[k],candidate=y[k])for k in sorted(ks)]
                pairs[f'{order}/{base}_vs_{arm}/{tag}']=dict(base_exact=len(a),candidate_exact=len(b),both_exact=len(a&b),gained=rec(b-a),lost=rec(a-b),all_first_score_sha_equal=sum(x[k]['first_score_sha']==y[k]['first_score_sha']for k in x))
    if ('AB','hybrid')in done and ('AB','hybrid_route_sham')in done:
        for tag in ('post-first','retention-first','post-second'):
            x,y=groups[('AB','hybrid_route_sham',tag)],groups[('AB','hybrid',tag)];req(set(x)==set(y),'same source sham comparator');a={k for k in x if x[k]['exact']};b={k for k in y if y[k]['exact']};rec=lambda ks:[dict(source=k,base=x[k],candidate=y[k])for k in sorted(ks)];pairs[f'AB/hybrid_route_sham_vs_hybrid/{tag}']=dict(base_exact=len(a),candidate_exact=len(b),both_exact=len(a&b),gained=rec(b-a),lost=rec(a-b),all_first_score_sha_equal=sum(x[k]['first_score_sha']==y[k]['first_score_sha']for k in x))
    return dict(scope='exploratory actual ordinary full native answer distribution and same-source gained/lost, no target routing or universal role acquisition inference',status=None if terminal is None else terminal['status'],complete_restored_arms=sorted(done),panels=out,paired=pairs)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:{'base_exact':v['base_exact'],'candidate_exact':v['candidate_exact'],'both':v['both_exact'],'gained':len(v['gained']),'lost':len(v['lost'])}for k,v in d['paired'].items()if k.endswith('post-second')})
if __name__=='__main__':main()
