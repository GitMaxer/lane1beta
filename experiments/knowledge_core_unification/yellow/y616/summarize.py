"""Aggregate independent paired actual audits, compact physical metrics only."""
import json,sys
from pathlib import Path
from fractions import Fraction
SEEDS=(28681,28683,28687)
def summarize(root):
 o=[]
 for s in SEEDS:
    a=json.loads((root/f'{s}.audit.json').read_text());assert a['seed']==s and a['planned']==8 and len(a['panels'])==8
    arms={}
    for k in ('single','double'):
        rows=[p['arms'][k] for p in a['panels'] if p['admission']=='current_panel']
        arms[k]=dict(attempted=8,qualified=sum(r['status']=='qualified_actual' for r in rows),actual_no_drive=sum(r['status']=='actual_no_drive_refusal' for r in rows),observed=sum(r['observed'] for r in rows),tonic_units=sum(r['tonic_units'] for r in rows),mass_units=int(sum(Fraction(*r['spent']) for r in rows)*2**22),speculative=sum(r['speculative'] for r in rows),active_stock_probes=sum(r['physical_stock_probes'] for r in rows),examined_nominees=sum(r['candidate_attempts'] for r in rows))
    comparisons=[p for p in a['panels'] if p['admission']=='current_panel']
    alt=sum(p['comparison']['alternative_success'] for p in comparisons);same=sum(p['comparison']['shared_actual_exact'] for p in comparisons)
    both=[p for p in comparisons if p['arms']['single']['status']==p['arms']['double']['status']=='qualified_actual']
    assert all(p['arms']['single']['spent']==p['arms']['double']['spent'] and p['arms']['single']['tonic_units']==p['arms']['double']['tonic_units'] for p in both)
    assert arms['double']['qualified']-arms['single']['qualified']==alt
    o.append(dict(seed=s,raw_sha=a['raw_sha'],committed=a['committed'],speculative=a['speculative'],history_ticks=a['history_ticks'],arms=arms,primary_exact=sum(p['comparison']['primary_exact'] for p in comparisons),shared_actual_exact=same,alternative_success=alt,both_success_cost_equal=len(both),panels=a['panels']))
 pooled={k:{v:sum(r['arms'][k][v] for r in o) for v in o[0]['arms'][k]} for k in ('single','double')}
 gain=[r['alternative_success'] for r in o];gate=sum(v>0 for v in gain)>=2 and sum(gain)>=2 and all(r['primary_exact']==8 and r['shared_actual_exact']+r['alternative_success']==8 for r in o)
 return dict(owners=o,pooled=pooled,owner_gains=gain,strict_prospective_gate=gate,primary_exact=sum(r['primary_exact'] for r in o),shared_actual_exact=sum(r['shared_actual_exact'] for r in o),alternative_success=sum(gain),both_success_cost_equal=sum(r['both_success_cost_equal'] for r in o),committed=sum(r['committed'] for r in o),speculative=sum(r['speculative'] for r in o),physical_authority=False,production_activation=False)
if __name__=='__main__':
 d=summarize(Path(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(d,indent=2)+'\n');print({k:v for k,v in d.items() if k!='owners'})
