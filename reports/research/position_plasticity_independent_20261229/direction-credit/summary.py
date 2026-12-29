"""Verify native paired receipts and summarize post-wave free outcomes and anchor constraints."""
import argparse,json,math
from pathlib import Path

def same_pre(a,b):
 return a['initial']==b['initial'] and a['rng']==b['rng'] and a['snapshots'][0]==b['snapshots'][0]
def outcome(a):
 s=a['snapshots'][-1];qs=s['queries'];free=[q for q in qs if not q['teacher']];teacher=[q for q in qs if q['teacher']];mixed=[r for q in teacher for r in q['rows'] if r['target']==11376 and r['fresh']];physical=[r for q in teacher for r in q['rows'] if r['fresh']];eos=[r for r in physical if r['target']==50256]
 return dict(free_by_case=[sum(q['complete'] for q in free if q['i']==i) for i in (0,1)],free=[q['complete'] for q in free],teacher_correct=sum(r['margin']>0 for r in physical),teacher_physical=len(physical),mixed_margins=[r['margin'] for r in mixed],eos_correct=sum(r['margin']>0 for r in eos),eos_physical=len(eos),eventless=sum(not r['fresh'] for q in teacher for r in q['rows']),wave_update_norm=sum(r['actual_update_norm'] for r in a['trace'] if r['wave']==s['wave']),decisions=[q['decisions'] for q in free])
def compare(a,d,s):
 assert a['seed']==d['seed']==s['seed'] and a['boundary']==d['boundary']==s['boundary'] and same_pre(a,d) and same_pre(d,s)
 assert all(x['prefix_exact'] and x['rollback_verified'] for x in (a,d,s));assert d['anchor_keys']==s['anchor_keys']
 before=outcome(dict(snapshots=[a['snapshots'][0]],trace=a['trace']))
 records=[outcome(x) for x in (a,d,s)]
 keys=[{tuple(r['key']):r for r in arm['interventions']} for arm in (d,s)];common=sorted(set(keys[0])&set(keys[1]));norms=[(keys[0][k]['actual_norm'],keys[1][k]['actual_norm']) for k in common]
 r=dict(seed=a['seed'],boundary=a['boundary'],before=before,stock=records[0],direction=records[1],sham=records[2],anchor_keys=d['anchor_keys'],matched=len(common),direction_events=len(keys[0]),sham_events=len(keys[1]),max_abs_norm_difference=max((abs(x-y) for x,y in norms),default=0),matched_path_norm=[sum(x for x,y in norms),sum(y for x,y in norms)],preserved_pre_free=[sum(old and new for old,new in zip(before['free'],x['free'])) for x in records],pre_free=sum(before['free']),direction_status={k:sum(r['status']==k for r in d['interventions']) for k in sorted(set(r['status'] for r in d['interventions']))},direction_anchor_violations=sum(r['violations'] for r in d['interventions']),sham_anchor_violations=sum(r['violations'] for r in s['interventions']),stock_hypothetical_violations=sum(r['stock_violation_count'] for r in d['interventions']),minimum_direction_slack=min(r['min_slack'] for r in d['interventions']),max_prediction_error=max(r['prediction_max_error'] for r in d['interventions']+s['interventions']),direction_norm_ratios=[r['feature_norm_ratio'] for r in d['interventions']],ticks=d['physical_ticks']+s['physical_ticks'],SLL=d['scored']+s['scored'])
 assert r['direction_anchor_violations']==0
 return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--dir',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);a=p.parse_args();rows=[]
 for seed in (302,304):
  for b in (2,8):
   x=json.loads((a.prior/f'{seed}_{b}_70.json').read_text());d=json.loads((a.dir/f'{seed}_{b}_direction.json').read_text());s=json.loads((a.dir/f'{seed}_{b}_sham.json').read_text());rows.append(compare(x,d,s))
 result=dict(rows=rows,physical_ticks=sum(r['ticks'] for r in rows),SLL=sum(r['SLL'] for r in rows),full_pairs=len(rows),arms={k:dict(free=sum(sum(r[k]['free_by_case']) for r in rows),teacher_correct=sum(r[k]['teacher_correct'] for r in rows),teacher_physical=sum(r[k]['teacher_physical'] for r in rows),eos_correct=sum(r[k]['eos_correct'] for r in rows),eos_physical=sum(r[k]['eos_physical'] for r in rows),eventless=sum(r[k]['eventless'] for r in rows)) for k in ('stock','direction','sham')})
 (a.dir/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2));
 for r in rows:print(r['seed'],r['boundary'],[r[k]['free_by_case'] for k in ('before','stock','direction','sham')],r['matched'],r['direction_status'],r['direction_anchor_violations'],r['sham_anchor_violations'],r['max_abs_norm_difference'],r['matched_path_norm'],r['minimum_direction_slack'])
