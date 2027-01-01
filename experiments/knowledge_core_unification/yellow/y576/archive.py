"""Re-audit Y573 actual owners, separate CAL seal before retrospective HELD."""
import argparse,json
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y571.calibrate import body,need
try:
 from experiments.knowledge_core_unification.yellow.y573.audit import CAL,HELD,load
except ModuleNotFoundError as ex:
 if 'y573' not in str(ex):raise
 # Only staging while Y573 not yet copied into branch. Caller explicitly
 # supplies authorized sibling scratch stage on PYTHONPATH.
 from audit import CAL,HELD,load
from experiments.knowledge_core_unification.yellow.y576.adaptive import seal_cal,controls

def obtain(root,ids,original):
 out={};meta=[]
 for s,r in zip(ids,original,strict=True):
  rows,m=load(root/f'{s}.json')
  need(s==r['seed']==m['seed'] and m['eligible'] and m['archive_sha']==r['archive_sha'] and m['rows_sha']==r['rows_sha'] and len(rows)==128,'original independently audited Y573 owner receipts')
  out[s]=rows;meta.append(dict(seed=s,archive_sha=m['archive_sha'],rows_sha=m['rows_sha'],physical_ticks_original=m['physical_ticks'],new_ticks=0,two_positive=m['two_positive']))
 return out,meta
def evaluate(root,out):
 c=json.loads((root/'cal_seal.json').read_text());body(c);need(c['status']=='cal_admitted' and c['cal_seal']['temperature']==1. and tuple(c['cal_owners'])==CAL and tuple(c['held_planned'])==HELD,'actual Y573 fixed source-free CAL result')
 ca,cm=obtain(root,CAL,c['cal_meta']);cal=seal_cal(ca);body(cal)
 need(cal['owners']==list(CAL),'only fixed CAL owner split')
 # Persist adaptive CAL seal before even reading existing HELD metadata
 # or opening HELD raw owner observations, in this retrospective stage.
 (out/'cal_seal.json').write_text(json.dumps(cal,indent=2)+'\n')
 cal_ctrl=controls(ca,cal)
 h=json.loads((root/'held_summary.json').read_text());body(h);need(h['cal_receipt_sha']==c['sha'] and h['status']=='qualification_refusal' and h['result']['held_gate']['admitted'] is False,'retain actual Y573 held owner support refusal')
 he,hm=obtain(root,HELD,h['held_meta']);need(not set(ca)&set(he),'owner-disjoint existing HELD retrospective diagnostics')
 results=controls(he,cal);g=results['genuine'];base=g['baseline']['frob'];r=g['owner_balanced'];wins=sum(o['metric']['nll']<o['baseline']['frob']['nll'] for o in g['owners'])
 improvement=(base['kl']-r['kl'])/base['kl'] if base['kl']>0 else None
 potential=improvement is not None and improvement>=.05 and wins>=5 and not g['support']['fp'] and not g['support']['fn']
 doc=dict(status='retrospective_potential_unqualified' if potential else 'retrospective_no_predeclared_potential',cal_seal_sha=cal['sha'],cal_original_y573_sha=c['sha'],held_original_y573_sha=h['sha'],cal_meta=cm,held_meta=hm,cal_controls=cal_ctrl,held_controls=results,held_qualification_y573_refused=True,held_owner_gate=h['result']['held_gate'],potential=dict(held_relative_kl_improvement=improvement,held_nll_wins=wins,min_relative_kl=.05,min_owner_wins=5,passed=potential),physical_authority=False,causal_effect=False,additional_ticks=0)
 return dict(doc,sha=digest(doc))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('raw',type=Path);p.add_argument('out',type=Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);r=evaluate(a.raw,a.out);(a.out/'summary.json').write_text(json.dumps(r,indent=2)+'\n');print(r['status'],r['potential'])
