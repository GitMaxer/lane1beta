"""Public aggregates only. Do not copy raw neural or generative traces."""
import json,argparse,re
from pathlib import Path
from collections import Counter

def measure(v):
    rr=[x['outcome'][0] for x in v['rows']]
    return dict(attempts=len(rr),complete=sum(x['complete'] for x in rr),
        first_correct=sum(x['prefix']>=1 for x in rr),two_token_prefix=sum(x['prefix']>=2 for x in rr),
        natural_eos=sum(x['native_eos'] for x in rr),ticks=v['ticks'])

def causal(d):
    res=dict(status=d['status'],physical_ticks=d['physical_ticks'],
        pages_acquired=sum(x['status']=='acquired' for x in d.get('observation',[])),
        observation_ticks=sum(x['ticks'] for x in d.get('observation',[])),preflight=d.get('preflight',[]),
        parent_restored=d.get('parent_restored',False),bank_unchanged=d.get('bank_unchanged',False),arms={})
    for k in ('before_stock','before_typed','before_old'):
        if k in d:res[k]=measure(d[k])
    for m,a in d['arms'].items():
        doses=[r for l in a['training'] for w in l['windows'] for r in w['deliveries'] if r['dose']>0]
        ar=dict(lessons=len(a['training']),teach_ticks=sum(l['ticks'] for l in a['training']),
                updates=sum(l['updates'] for l in a['training']),positive_doses=len(doses),
                direct_page_doses=sum(r['record'].startswith('fact-') for r in doses),
                source_only_doses=sum(r['record']=='source_only' for r in doses),
                sham_doses=sum(r['record'].startswith('sham:') for r in doses),
                dose_sum=sum(r['dose'] for r in doses),actual_dose_sum=sum(r['actual_delta_norm'] for r in doses),teach_wall_seconds=sum(l['elapsed'] for l in a['training']),
                synaptic_changes={k:{'changed':v['changed'],'l2':v['l2']} for k,v in a.get('synaptic_changes',{}).items()},
                read_rollback_exact=a.get('read_rollback_exact',False))
        for k in ('free_stock','free_typed','old_retention','chart_retention'):
            if k in a:ar[k]=measure(a[k])
        res['arms'][m]=ar
    res['dose_match']=d.get('dose_match')
    if 'qualification' in d:res['qualification']=dict(completed=d['qualification']['completed'],cases=len(d['qualification']['cases']),ticks=d['qualification']['ticks'],cold_exact=d.get('cold_exact',False))
    g=d['arms'].get('genuine',{}).get('synaptic_changes',{})
    res['represented_post_training_contrast']={}
    for m in ('observe','geometry_sham'):
        x=d['arms'].get(m,{}).get('synaptic_changes',{})
        common=g.keys()&x.keys()
        if common:
            assert all(g[k]['before_sha']==x[k]['before_sha'] for k in common)
            res['represented_post_training_contrast'][m]=dict(tensors=len(common),
                different_after=sum(g[k]['sha']!=x[k]['sha'] for k in common),
                distinct_tensors=sorted(k for k in common if g[k]['sha']!=x[k]['sha']))
    return res

def main():
    p=argparse.ArgumentParser();p.add_argument('private',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    res={'base':'aa05ed1a466d3bafdaa805b7366ef921a59d864a','racr_receiver_commit':'2859bfc3a7852f6dd708a4fef3817293db7ddf11','blue':'4249c53230af3f932771e55227c2cc49b40412db','causal':{}}
    f=a.private/'blue-contract.json'
    if f.exists():res['blue_contract']=json.loads(f.read_text())
    f=a.private/'tests.log'
    if f.exists():
        match=re.search(r'(\d+) passed',f.read_text())
        if match:res['focused_regressions_passed']=int(match.group(1))
    for seed in (28461,28463):
        f=a.private/f'{seed}-causal.json'
        if f.exists():res['causal'][str(seed)]=causal(json.loads(f.read_text()))
    f=a.private/'28463-cold-plasticity.json'
    if f.exists():res['cold_plasticity']=causal(json.loads(f.read_text()))
    a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
