"""Reproduce exact native prefix from independently audited Y503 archive.
All intervention/current raw receipts must equal original prefix; terminal
proof independently recomputed; host tail only actual stock event frames.
No old outcome copied into new owner.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y509.budget import certify,verify
from experiments.knowledge_core_unification.yellow.y485.online import event_pair,digest

def run(old,new):
 a=json.loads(old.read_bytes());b=json.loads(new.read_bytes());assert a['status']==b['status']=='complete' and a['seed']==b['seed'] and a['trained']==b['trained']
 assert all(a[k]==b[k] for k in ('limits','codecs','trees','policy_pin','warmup'))
 rows=[];old_ticks=new_ticks=0;old_baselines=set();new_baselines=set()
 for x,y in zip(a['attempts'],b['attempts'],strict=True):
  assert all(x[k]==y[k] for k in ('source','field_sha','source_pin','plan')) and set(x['arms'])==set(y['arms'])
  p=x['plan'];m=[[v['mass'] for v in z] for z in p['batches']]
  for mode,r in y['arms'].items():
   orig=x['arms'][mode];assert r['mode']==orig['mode']==mode and r['start']==orig['start'] and r['h_unchanged'] and orig['h_unchanged']
   old_baselines.add(orig['baseline']);new_baselines.add(r['baseline']);assert isinstance(r['baseline'],str) and len(r['baseline'])==64
   n=len(r['records']);assert n>0 and r['records']==orig['records'][:n] and n==r['route_ticks']
   assert r['physical_ticks']==n+len(r['tail']) and len(r['tail'])==r['tail_ticks']<=7 and r['physical_ticks']==8*math.ceil(n/8)
   assert r['final_clocks']==[r['start'][0]+r['physical_ticks']]*2
   assert [f['tick'] for f in r['tail']]==list(range(r['start'][0]+n+1,r['start'][0]+r['physical_ticks']+1))
   for f in r['tail']:event_pair(f,f['tick'])
   last=r['records'][-1]['receipt'];assert all(r[k]==last[k] for k in ('chain','spent','cursor')) and r['route_status']==last['status']
   t=r['terminal'];earliest=None
   if mode!='no_drive':
    for i,rec in enumerate(r['records'],1):
     rr=rec['receipt'];ck=certify(m,rr['cursor'],rr['spent'],p['budget'])
     if ck['status']=='terminal_budget_refusal' and earliest is None:earliest=(i,ck)
   if t is not None:
    assert mode!='no_drive' and earliest is not None and earliest[0]==n and verify(t) and digest(t)==digest(earliest[1]) and r['status']=='terminal_budget_refusal' and orig['status']=='horizon_refusal'
    assert r['field']['status']==orig['field']['status']=='refused' and r['physical_ticks']<orig['physical_ticks']
   else:
    # Nonterminated controls have exact positive/negative field outcomes and
    # all physical rows, optional tail included.
    assert earliest is None and r['status']==orig['status'] and r['tail']==orig['tail'] and r['records']==orig['records'] and r.get('field')==orig.get('field') and r['physical_ticks']==orig['physical_ticks']
   assert r['tonic_spent_units']==r['records'][-1]['tonic_spent_units']
   old_ticks+=orig['physical_ticks'];new_ticks+=r['physical_ticks']
   rows.append(dict(source=x['source'],mode=mode,old_status=orig['status'],status=r['status'],physical_old=orig['physical_ticks'],physical_new=r['physical_ticks'],prefix=n,prefix_sha=digest(r['records']),last_chain=r['chain'],terminal_sha=t['sha'] if t is not None else None,deficit=t['deficit'] if t is not None else None,field_status=r.get('field',{}).get('status'),tonic_spent_units=r['tonic_spent_units']))
 assert len(old_baselines)==len(new_baselines)==1;old_base=next(iter(old_baselines));new_base=next(iter(new_baselines))
 overhead=8+(20 if b['trained'] else 0);assert old_ticks+overhead==a['physical_ticks'] and new_ticks+overhead==b['physical_ticks']
 return dict(seed=a['seed'],prior_archive_sha=sha256(old.read_bytes()).hexdigest(),new_archive_sha=sha256(new.read_bytes()).hexdigest(),old_physical_ticks=a['physical_ticks'],new_physical_ticks=b['physical_ticks'],avoided_actual=a['physical_ticks']-b['physical_ticks'],baseline_hash_equal=old_base==new_base,old_baseline=old_base,new_baseline=new_base,rows=rows)
def main():
 p=argparse.ArgumentParser();p.add_argument('--old',type=Path,required=True);p.add_argument('--new',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 owners=[run(a.old/f'{s}.json',a.new/f'{s}.json') for s in (28041,28043,28047)];rows=[r for o in owners for r in o['rows']]
 summary=dict(physical_old=sum(o['old_physical_ticks'] for o in owners),physical_new=sum(o['new_physical_ticks'] for o in owners),avoided_actual=sum(o['avoided_actual'] for o in owners),exact_prefix_arms=len(rows),terminal=sum(r['terminal_sha'] is not None for r in rows),positive_controls=sum(r['field_status']=='qualified_support_assisted' for r in rows),shadow_controls=sum(r['status']=='shadow_complete' for r in rows),whole_baseline_hash_equal=sum(o['baseline_hash_equal'] for o in owners))
 a.out.write_text(json.dumps(dict(scope='actual independent native reproduction using exact prefix before terminal budget certificate',summary=summary,owners=owners),separators=(',',':'),allow_nan=False)+'\n');print(summary)
if __name__=='__main__':main()
