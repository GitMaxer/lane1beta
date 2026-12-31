"""Per-case frozen-owner causal revision and restoration accounting."""
import argparse,json,collections
from pathlib import Path

def analyze(r):
    arms=r.get('arms',{});base=dict(seed=r['seed'],mode=r['mode'],status=r['status'],available=list(arms),ticks=r.get('total_actual_ticks'),baseline_qualified=r.get('baseline_qualified'))
    if 'M0'not in arms:return base
    cases={x['key']:x for x in r['cases']};get=lambda stage:{x['case_id']:x for x in arms[stage]['post']['rows']};B=get('M0');base['baseline']=dict(correct=sum(x['completed_correct']for x in B.values()),eos=sum(x['learned_eos']for x in B.values()),train=sum(x['completed_correct']for x in B.values()if x['family_id']=='train'),newform=sum(x['completed_correct']for x in B.values()if x['family_id']=='newform'))
    if 'M1'not in arms or 'M2'not in arms:return base
    C=get('M1');D=get('M2');assert set(B)==set(C)==set(D)==set(cases)
    t0={x['prompt']:x for x in arms['M0']['transport']};t1={x['prompt']:x for x in arms['M1']['transport']};t2={x['prompt']:x for x in arms['M2']['transport']}
    surfaces=lambda a,b:a['surface_ids']==b['surface_ids'] and a['decision_ids']==b['decision_ids']
    rows=[]
    for key,c in cases.items():
        a,b,d=B[key],C[key],D[key];p=c['prompt'];x,y,z=t0[p],t1[p],t2[p]
        rows.append(dict(key=key,visible=c['visible'],form=c['split'],affected=c['affected'],expected=c['expected'],observed=[a['observed_output'],b['observed_output'],d['observed_output']],correct=[a['completed_correct'],b['completed_correct'],d['completed_correct']],eos=[a['learned_eos'],b['learned_eos'],d['learned_eos']],surface_same_M1=surfaces(a,b),surface_restored=surfaces(a,d),receipt_same_M1=a['observed_receipt_sha256']==b['observed_receipt_sha256'],receipt_restored=a['observed_receipt_sha256']==d['observed_receipt_sha256'],raw_q_same=x['raw_sha']==y['raw_sha'],presented_changed=x['presented_sha']!=y['presented_sha'],ca3_changed=x['selected_sha']!=y['selected_sha'],ca3_restored=x['selected_sha']==z['selected_sha']))
    protected=[x for x in rows if not x['affected']];changed=[x for x in rows if x['affected']];baseline_good=[x for x in changed if x['correct'][0]]
    def agg(v):return dict(total=len(v),correct=[sum(x['correct'][i]for x in v)for i in range(3)],eos=[sum(x['eos'][i]for x in v)for i in range(3)],all_three=sum(all(x['correct'])for x in v),surface_changed_M1=sum(not x['surface_same_M1']for x in v),receipt_same_M1=sum(x['receipt_same_M1']for x in v),surface_restored=sum(x['surface_restored']for x in v),receipt_restored=sum(x['receipt_restored']for x in v),raw_q_same=sum(x['raw_q_same']for x in v),presented_changed=sum(x['presented_changed']for x in v),ca3_changed=sum(x['ca3_changed']for x in v),ca3_restored=sum(x['ca3_restored']for x in v))
    base.update(protected=agg(protected),affected=agg(changed),affected_baseline_correct=agg(baseline_good),all=agg(rows),rows=rows)
    return base

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('inputs',type=Path,nargs='+');p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[analyze(json.loads(x.read_text()))for x in a.inputs];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n');print([{k:v for k,v in x.items()if k!='rows'}for x in rows])
