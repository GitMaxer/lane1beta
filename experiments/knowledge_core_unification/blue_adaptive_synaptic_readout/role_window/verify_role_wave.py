"""Recompute aggregate proof from synthetic-lesson native receipts, no new ticks."""
from __future__ import annotations
import argparse,json,math
from pathlib import Path
from collections import Counter

def matched(a,b,rtol=.05):
    if len(a)!=len(b):return False
    for x,y in zip(a,b,strict=True):
        if (x['tick'],x['zone'])!=(y['tick'],y['zone']):return False
        if abs(x['dose']-y['dose'])>rtol*max(x['dose'],y['dose'],1e-12):return False
    return True

def key(d):
    return d['record'],d['role'],d['zone'],d['tile'],d['geometry'],d['weight']

def pkey(p):
    return p['address']['record'],p['address']['role'],p['zone'],p['tile'],p['geometry'],p['weight']

def verify(records):
    metrics=Counter();panels={n:Counter() for n in ('unread_first','repeat_prefix','reverse_order')}
    for r in records:
        metrics['owners']+=1;metrics['physical_ticks']+=r['physical_ticks'];metrics['train_ticks']+=r['train_ticks']
        metrics['pages']+=r['page_count']
        ticks=0
        for c in r['cases']:
            arms=c['arms'];base=arms['observe']
            metrics['assigned_cases']+=1;metrics['noop_parity']+=c['exact_noop'];metrics['first_prefix_parity']+=c['exact_first_prefix']
            if not (c['exact_noop'] and c['exact_first_prefix']):raise ValueError('native parity')
            pref=base['records'][0]
            for arm,x in arms.items():
                ticks+=x['ticks'];metrics['eval_arms']+=1;metrics['eval_ticks']+=x['ticks'];metrics['decoder_windows']+=x['windows']
                metrics['native_direct']+=x['counts']['direct'];metrics['source_fallback']+=x['counts']['fallback']
                metrics['empty_outputs']+=not x['tokens'];metrics['natural_eos']+=x['eos'];metrics['complete']+=x['exact'];metrics['eventful_windows']+=sum(x['events'])
                metrics['exact_basal_deliveries']+=x.get('basal_exact_deliveries') or 0
                if arm=='bridge_observe':
                    clock=arms['clock']
                    if any(clock[k]!=x[k] for k in ('ticks','tokens','eos','exact','ca3','counts','scores','features','mesh','events')):raise ValueError('bridge no-op drift')
                    metrics['bridge_noop_parity']+=1
                if arm=='clock':continue
                for a in x['records']:
                    if a['token_events']!=[True]+[False]*(a['ticks']-1):raise ValueError('one onset')
                    if a['first_frames']!=pref['first_frames'] or a['first_deliveries']!=pref['first_deliveries']:
                        raise ValueError('first actual prefix not equal')
                    permitted={pkey(p) for p in a['routes']}
                    seen=set()
                    for d in a['first_deliveries']+a['second_deliveries']:
                        if key(d) not in permitted:raise ValueError('unleased delivery')
                        if d['dose']>0:seen.add(key(d))
                    f={key(d) for d in a['first_deliveries'] if d['dose']>0};s={key(d) for d in a['second_deliveries'] if d['dose']>0}
                    if len(s-f)!=len(a['second_new_roles']):raise ValueError('new roles mismatch')
                    metrics['instrumented_direct']+=a['direct_first']+a['direct_second']
                    metrics['direct_first']+=a['direct_first'];metrics['direct_second']+=a['direct_second']
                    metrics['planner_deferred']+=len(a['planner_deferred'])
                    metrics['authorized_undelivered']+=len(a['authorized_undelivered']);metrics['second_new_roles']+=len(s-f)
                    metrics['all_roles_first']+=len(f)==len(permitted)
                    if arm=='bridge_observe':
                        d=a['prefix_diagnostic'];c=d['compact_temporal_diagnostics']
                        if not c['available'] or d['native_utility_qualified'] or d['action'] is not None:raise ValueError('native bridge claim')
                        metrics['bridge_diagnostics']+=1;metrics['bridge_tagged_role_events']+=c['tagged_role_events']
                        metrics['bridge_nonzero_moment']+=c['moment_l2']>0
                if arm in panels:
                    q=panels[arm];q['assigned']+=1
                    m=matched(pref['second_deliveries'],x['records'][0]['second_deliveries'])
                    q['actual_slot_dose_matched']+=m
                    q['score_changed']+=x['scores']!=base['scores'];q['score_changed_matched']+=m and x['scores']!=base['scores']
                    q['mesh_changed']+=x['mesh']!=base['mesh'];q['mesh_changed_matched']+=m and x['mesh']!=base['mesh']
        if ticks+r['train_ticks']!=r['physical_ticks']:raise ValueError('physical ticks')
    return dict(metrics=dict(metrics),comparisons={k:dict(v) for k,v in panels.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(verify([json.loads(x.read_text()) for x in a.paths]),indent=2))
