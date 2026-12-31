"""Recompute historical M0 and actual revised M1; only audit candidate lists.
Frozen M0 causal control is scored against M1 targets after reading receipts.
"""
import argparse,json
from pathlib import Path
from collections import Counter
import numpy as np
from .wave21_native_revision import prepare
from .wave22_class_control import candidates
from ..blue_wave18_ca3_source_gate.gate import Witness,require
from .context_reference_lease import ALL

def audit(path,assets):
    x=json.loads(path.read_text());seed=x['seed'];rows,stages,prov=prepare(seed,assets)
    require(prov['source_pins']==x['source']['source_pins'],'exact source generation reproduction')
    hist=prov['source_pins'][0]
    w={int(i):Witness(**v)for i,v in x['repair_bank']['witnesses'].items()};bank={int(i):v for i,v in x['repair_bank']['bank'].items()}
    report=[]
    for key in ALL:
        p=stages[1]['source'].posterior(key)
        a=sorted(candidates(w,bank,p,hist));b=sorted(candidates(w,bank,p,hist,class_only=True))
        report.append(dict(key=key,posterior=list(p),tv=a,class_index=b,equal=a==b))
    old={r['case_id']:r for r in x['arms']['M0']['post']['rows']};mid={r['case_id']:r for r in x['arms']['M1']['post']['rows']}
    # On a frozen M0 retained owner and cue, same reads by definition; expected
    # class changes only in evaluator. Use actual generated content strings.
    frozen=[]
    for r in rows:
        a=old[r['key']];target=r['expected'][1];frozen.append(dict(key=r['key'],affected=r['affected'],old_completed=bool(a['completed_correct']),M1_expected=target,generated=a['observed_output'],frozen_M0_completed=bool(a['learned_eos'] and a['observed_output'].strip()==target),natural_EOS=bool(a['learned_eos']),receipt=a['observed_receipt_sha256']))
    return dict(seed=seed,source_pins=hist,source_current=prov['source_pins'][1],candidate_sets=report,equivalent=sum(r['equal']for r in report),bank_rows=len(bank),frozen_M0=frozen,native_ticks_added=0)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--paths',type=Path,nargs='+',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[audit(x,a.assets)for x in a.paths];a.out.write_text(json.dumps(res,indent=2,allow_nan=False));print([(x['seed'],x['equivalent'],x['bank_rows'])for x in res])
