"""Source-versus-native uncertainty metrics from independent held empirical
labels. Preserve exact physical receipts, separate unknown false positives."""
import argparse,json
from pathlib import Path
def summarize(path):
    x=json.loads(path.read_text());cases={r['key']:r for r in x['cases']};base={r['case_id']:r for r in x['arms']['M0']['post']['rows']};out=dict(file=path.name,seed=x['seed'],mode=x['mode'],status=x['status'],ticks=x.get('total_actual_ticks'),arms={})
    for arm,a in list(x['arms'].items())+list(x.get('repair_arms',{}).items()):
        stage=int(arm[1])if arm.startswith('M')else 1;p=a['post'];rows=p['rows'];unknown=[r for r in rows if cases[r['case_id']]['expected'][stage]=='unknown'];affected=[r for r in rows if cases[r['case_id']]['affected']];prot=[r for r in rows if not cases[r['case_id']]['affected']]
        out['arms'][arm]=dict(n=len(rows),exact=p['completed_correct'],eos=p['learned_eos'],source_expected_correct=sum(cases[r['case_id']]['source_expected'][stage]==cases[r['case_id']]['expected'][stage]for r in rows),unknown_n=len(unknown),unknown_exact=sum(r['completed_correct']for r in unknown),false_unknown=sum(r['observed_output'].strip()=='unknown'and cases[r['case_id']]['expected'][stage]!='unknown'for r in rows),affected_n=len(affected),affected_exact=sum(r['completed_correct']for r in affected),affected_unknown_exact=sum(r['completed_correct']and cases[r['case_id']]['expected'][stage]=='unknown'for r in affected),affected_unknown_n=sum(cases[r['case_id']]['expected'][stage]=='unknown'for r in affected),protected_exact=sum(r['completed_correct']for r in prot),protected_n=len(prot),protected_receipt_exact=sum(r['observed_receipt_sha256']==base[r['case_id']]['observed_receipt_sha256']for r in prot),all_receipt_exact=sum(r['observed_receipt_sha256']==base[r['case_id']]['observed_receipt_sha256']for r in rows),actual_row_changes=sum(r.get('changed',False)for r in a.get('transport',[]))if arm in x.get('repair_arms',{})else None)
    if 'repair_bank'in x:out['historical_rows']=len(x['repair_bank']['bank'])
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--paths',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();rows=[summarize(p)for p in a.paths];a.out.write_text(json.dumps(rows,indent=2));print([(x['seed'],x['mode'],x['status'],x['ticks'])for x in rows])
