"""Summarize actual native receipts, including negative gates and no held
claims when not completed. No training, no raw teacher reconstruction.
"""
import argparse,json
from pathlib import Path
from collections import defaultdict

def summarize(path):
    x=json.loads(path.read_text());rows=x.get('cases',[]);cases={r['key']:r for r in rows};result=dict(file=path.name,seed=x.get('seed'),mode=x.get('mode'),status=x.get('status'),error=x.get('error'),ticks=x.get('total_actual_ticks'),baseline_qualified=x.get('baseline_qualified'),source=x.get('source',{}).get('source_pins'),arms={})
    if not rows:return result
    baseline={r['case_id']:r for r in x.get('arms',{}).get('M0',{}).get('post',{}).get('rows',[])}
    for arm,a in list(x.get('arms',{}).items())+list(x.get('repair_arms',{}).items()):
        p=a['post'];rr=p['rows'];affected=[r for r in rr if cases[r['case_id']]['affected']];protected=[r for r in rr if not cases[r['case_id']]['affected']]
        pairs=defaultdict(list)
        for r in affected:pairs[tuple(cases[r['case_id']]['visible'])].append(bool(r['completed_correct']))
        sm=dict(correct=p['completed_correct'],eos=p['learned_eos'],n=len(rr),affected=sum(r['completed_correct']for r in affected),affected_n=len(affected),protected=sum(r['completed_correct']for r in protected),protected_n=len(protected),affected_both_forms=sum(len(v)==2 and all(v)for v in pairs.values()),affected_tuples=len(pairs),protected_receipt_exact=sum(r['observed_receipt_sha256']==baseline[r['case_id']]['observed_receipt_sha256']for r in protected),all_receipt_exact=sum(r['observed_receipt_sha256']==baseline[r['case_id']]['observed_receipt_sha256']for r in rr),physical_ticks=p['physical_ticks'])
        sm['by_split']={s:dict(n=sum(r['family_id']==s for r in rr),exact=sum(r['completed_correct']and r['family_id']==s for r in rr),eos=sum(r['learned_eos']and r['family_id']==s for r in rr))for s in sorted({r['family_id']for r in rr})}
        if arm in x.get('repair_arms',{}):sm['actual_row_changes']=sum(r.get('changed',False)for r in a.get('transport',[]))
        result['arms'][arm]=sm
    if 'class_index_audit'in x:
        result['class_index_equal']=sum(r['tv_set']==r['class_set']for r in x['class_index_audit']);result['class_index_total']=len(x['class_index_audit'])
    if baseline:
        result['frozen_M0_scored_M1_affected']=sum(r['learned_eos']and r['observed_output'].strip()==cases[k]['expected'][1]for k,r in baseline.items()if cases[k]['affected'])
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paths',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[summarize(p)for p in a.paths];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print([(x['seed'],x['status'],x['ticks'])for x in rows])
