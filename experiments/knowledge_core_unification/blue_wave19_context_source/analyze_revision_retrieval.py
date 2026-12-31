"""Same-native-owner M1 source-compatible historical retrieval controls."""
import argparse,json,collections
from pathlib import Path

def analyze(r):
 c={x['key']:x for x in r['cases']};base=r['arms'].get('M1');A=r.get('repair_arms',{});b=r.get('repair_bank',{});out=dict(seed=r['seed'],mode=r['mode'],status=r['status'],ticks=r.get('total_actual_ticks'),frozen_pin=r.get('frozen_pin'),qualified_rows=len(b.get('witnesses',{})),actual_bank_rows=len(b.get('bank',{})),arms={})
 if base is None:return out
 B={x['case_id']:x for x in base['post']['rows']};M0={x['case_id']:x for x in r['arms']['M0']['post']['rows']};affected=[k for k in c if c[k]['affected']];protected=[k for k in c if not c[k]['affected']];prior=[k for k in affected if M0[k]['completed_correct']]
 for mode,a in {'baseline':base,**A}.items():
  rows={x['case_id']:x for x in a['post']['rows']};req=set(rows)==set(c);assert req;present={x['prompt']:x for x in a['transport']};qual=[x for x in a['transport']if c[next(k for k in c if c[k]['prompt']==x['prompt'])]['affected']];groups=collections.defaultdict(list)
  for k in affected:groups[tuple(c[k]['visible'])].append(rows[k]['completed_correct'])
  out['arms'][mode]=dict(affected_correct=sum(rows[k]['completed_correct']for k in affected),affected_EOS=sum(rows[k]['learned_eos']for k in affected),affected_both_forms=sum(all(z)for z in groups.values()),baseline_M0correct_affected=len(prior),baseline_M0correct_M1correct=sum(rows[k]['completed_correct']for k in prior),protected_correct=sum(rows[k]['completed_correct']for k in protected),protected_exact_receipts=sum(rows[k]['observed_receipt_sha256']==B[k]['observed_receipt_sha256']for k in protected),affected_surface_changed=sum(rows[k]['surface_ids']!=B[k]['surface_ids']for k in affected),affected_corrected=sum(rows[k]['completed_correct']and not B[k]['completed_correct']for k in affected),affected_lost=sum(B[k]['completed_correct']and not rows[k]['completed_correct']for k in affected),routing_changed=sum(x.get('changed',False)for x in qual),routing_status=dict(collections.Counter(x.get('status','stock')for x in qual)),interventions=dict(collections.Counter(x.get('intervention')or 'none'for x in qual)))
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('native',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();q=analyze(json.loads(a.native.read_text()));a.out.write_text(json.dumps(q,indent=2)+'\n');print(q)
