#!/usr/bin/env python3
"""G12 source-paired native availability; same-source physical read receipts.

Reuses independently qualified actual native frame analysis from 3481,
with G12 `arm` identity and all held/unseen source categories. This does
not assign causal physiological parameter or hardware energy semantics.
"""
import argparse,collections,json
from pathlib import Path
from audit_native_v3 import iter_receipts,req
from audit_availability import panel,summarize

def run(path):
    groups=collections.defaultdict(dict);completed=set();restored=set();terminal=None
    for r in iter_receipts(path):
        st=r['stage'];g=(r.get('order'),r.get('arm'))
        if st=='panel'and r.get('arm')is not None and r['tag']in('post-first','retention-first','post-second'):
            x=panel(r)
            if x is not None:x['category']=r['category'];groups[(*g,r['tag'])][r['key']]=x
        elif st=='arm_terminal'and r['status']=='COMPLETE':completed.add(g)
        elif st=='arm_restored':restored.add(g)
        elif st=='terminal':terminal=r
    exact=completed&restored;out={};comparisons={}
    for k,rs in groups.items():
        if k[:2]not in exact:continue
        out['/'.join(k)]=summarize(list(rs.values()))
        if k[1]=='stock'or(k[0],'stock')not in exact:continue
        a=groups[(k[0],'stock',k[2])];req(set(a)==set(rs),'exact same-source availability cohort');pairs=[(a[x],rs[x])for x in a];lost=[(x,y)for x,y in pairs if x['eventful']and not y['eventful']];gain=[(x,y)for x,y in pairs if not x['eventful']and y['eventful']]
        comparisons['/'.join(k)]=dict(pairs=len(pairs),eventful_both=sum(x['eventful']and y['eventful']for x,y in pairs),lost=[dict(key=x['key'],stock=x,candidate=y)for x,y in lost],gained=[dict(key=x['key'],stock=x,candidate=y)for x,y in gain],lost_native_statuses=dict(collections.Counter(y['status']for x,y in lost)),lost_by_category=dict(collections.Counter(y['category']for x,y in lost)),lost_candidate_summary=summarize([y for x,y in lost]))
    return dict(scope='actual same source physical availability, completed restored arms, no hardware energy or causal physiological parameter inference',status=None if terminal is None else terminal['status'],complete_restored_arms=sorted(exact),summary=out,paired_stock=comparisons)

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,sort_keys=True,indent=2,allow_nan=False)+'\n');print({k:dict(lost=len(v['lost']),gained=len(v['gained']),lost_decode_all_zero=v['lost_candidate_summary']['all']['all_decode_spikes_zero'],lost_native_statuses=v['lost_native_statuses'])for k,v in d['paired_stock'].items()})
if __name__=='__main__':main()
