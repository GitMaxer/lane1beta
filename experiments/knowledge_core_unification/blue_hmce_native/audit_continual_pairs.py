#!/usr/bin/env python3
"""Per-source exact native acquisition/continual retention, no hidden gate.

Read actual free source answers before/after second phase; eventless is loss if
previously exact. Distinguishes unconditional total from selected denominator.
"""
import argparse,collections,gzip,json
from pathlib import Path
from audit_native_v2 import score,req

def compact(r):
    ds=r['ranks'];[score(x)for x in ds]
    first=ds[0]if ds else None
    exact=bool(r['exact'])
    want=r['expected'];actual=r['actual']
    check=bool(want and actual['decision_ids']==want and actual['learned_eos'] and actual['eventless_decisions']==0 and actual['observed_output'].strip())
    req(not exact or check,'exact prior native answer receipt')
    return dict(source=r['key'],split=r['split'],target=want,actual=actual['decision_ids'],surface=actual['observed_output'],eventful_first=bool(first and first['eventful']),exact=exact,learned_eos=bool(actual['learned_eos']),first_score_sha=first['score_f32_sha256']if first else None,first_winner=first.get('winner')if first else None,free_ticks=actual['physical_ticks'])

def compare(pre,post):
    req(set(pre)==set(post),'paired same source cohort')
    prior=[k for k,a in pre.items()if a['exact']];retain=[k for k in prior if post[k]['exact']];lost=[k for k in prior if not post[k]['exact']]
    return dict(n=len(pre),prior_exact=len(prior),retained=len(retain),lost=len(lost),retention_fraction=len(retain)/len(prior)if prior else None,newly_exact=sum(not pre[k]['exact']and post[k]['exact']for k in pre),lost_eventless=sum(not post[k]['eventful_first']for k in lost),retained_sources=[dict(source=k,prior=pre[k],after=post[k])for k in retain],lost_sources=[dict(source=k,prior=pre[k],after=post[k])for k in lost],newly_exact_sources=[dict(source=k,prior=pre[k],after=post[k])for k in pre if not pre[k]['exact']and post[k]['exact']])

def run(path):
    p=collections.defaultdict(dict);terms={};restored=set();op=gzip.open if str(path).endswith('.gz')else open
    with op(path,'rt')as f:
        for l in f:
            r=json.loads(l)
            if r['stage']=='arm_terminal'and r['status']=='COMPLETE':terms[(r['order'],r['mode'])]=r
            elif r['stage']=='arm_restored':restored.add((r['order'],r['mode']))
            elif r['stage']=='panel'and 'arm'in r and r['expected']:
                x=compact(r);p[(r['order'],r['arm'],r['tag'])][r['key']]=x
    result={}
    for k,t in terms.items():
        if k not in restored:continue
        a=p[(*k,'post-first')];b=p.get((*k,'retention-first'),{});c=p.get((*k,'post-second'),{});pre_second=p.get((*k,'pre-second'),{});start=p[(*k,'pre-first')]
        req(set(a)==set(start),'first source cohort')
        if not b or not c or not pre_second:continue
        ans=dict(strict_first_acquired=t['strict_first_acquired'],diagnostic_continuation=not t['strict_first_acquired'],second_started=t['second_started'],comparisons={})
        for split in('train','heldout','all'):
            filt=lambda x:{k:v for k,v in x.items()if split=='all'or v['split']==split}
            ans['comparisons'][split]=dict(first_acquisition=compare(filt(start),filt(a)),first_retention=compare(filt(a),filt(b)),second_acquisition=compare(filt(pre_second),filt(c)))
        result['/'.join(k)]=ans
    # Across candidates compare retention only on the intersection of exact
    # first-phase answers (and state this denominator), while in-arm full
    # prior sets remain separately reported. This avoids comparing different
    # easy/hard source pools as though they are identical.
    matched={}
    for k in terms:
        order,mode=k
        if mode=='stock'or'/'.join(k)not in result or f'{order}/stock'not in result:continue
        a=p[(order,'stock','post-first')];b=p[(order,mode,'post-first')];ra=p[(order,'stock','retention-first')];rb=p[(order,mode,'retention-first')]
        both=[key for key in a if a[key]['exact']and b[key]['exact']]
        matched[f'{order}/{mode}']=dict(both_prior_exact=len(both),stock_retained=sum(ra[q]['exact']for q in both),candidate_retained=sum(rb[q]['exact']for q in both),source_rows=[dict(source=q,stock_before=a[q],candidate_before=b[q],stock_after=ra[q],candidate_after=rb[q])for q in both])
    return dict(scope='actual complete restored arms; strict gate distinct from conditional diagnostic retention, no universal claim',arms=result,matched_prior_intersection=matched)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for k,r in d['arms'].items():print(k,'strict',r['strict_first_acquired'],{s:{q:(t['prior_exact'],t['retained'],t['lost'],t['newly_exact'])for q,t in x.items()}for s,x in r['comparisons'].items()})
if __name__=='__main__':main()
