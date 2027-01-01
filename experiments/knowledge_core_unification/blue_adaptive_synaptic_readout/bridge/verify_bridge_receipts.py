"""Reconcile aggregate actual role bridge receipts; raw afferent proof occurs in run."""
import argparse,json,math
from pathlib import Path

def verify(paths):
    rows=[]
    for p in paths:
        r=json.loads(p.read_text())
        if r['registered_vocab']!=50257 or len(r['cases'])!=2 or r['page_count']!=2:raise ValueError('incomplete full-vocab fixture')
        total=0;direct=0;fallback=0;joined=0;diag=0;success=0;empty=0;nat_eos=0;new_roles=0;prefix_roles=0
        score_changed=0;assigned=0;matched=0;parity=0;norms=[];tags=[]
        for c in r['cases']:
            a=c['arms'];names=('clock','observe','bridge','unread_bridge')
            if set(a)!=set(names) or not c['exact_noop_and_bridge']:raise ValueError('arm registration')
            for k in ('predictions','native_windows','physical_ticks'):
                if not a['clock'][k]==a['observe'][k]==a['bridge'][k]:raise ValueError('no-op failure')
            parity+=1
            if a['bridge']['diagnostics']!=a['unread_bridge']['diagnostics']:raise ValueError('prefix changed before action')
            for name in names:
                v=a[name];total+=v['physical_ticks'];joined+=v['basal_joined']
                success+=v['output']['completed_correct'];nat_eos+=v['output']['learned_eos'];empty+=v['output']['empty']
                for w in v['native_windows']:
                    allowed={(x['record'],x['role'],x['zone'],x['geometry']) for x in w['resonances']}
                    seen=set()
                    if not w['role_addressed'] or not w['acquired'] or w['ticks']!=8:raise ValueError('non-RACR window')
                    for d in w['deliveries']:
                        if d['dose']<=0:continue
                        key=(d['record'],d['kind'],d['zone'],d['geometry'])
                        if key not in allowed:
                            if d['record'] not in ('source','source_only'):raise ValueError('unregistered positive route')
                            fallback+=1;continue
                        direct+=1
                        if d['tick']<=w['start']+4:seen.add(key)
                        elif key not in seen:new_roles+=1;seen.add(key)
                    if name in ('bridge','unread_bridge'):prefix_roles+=sum(x['previous_positive'] for x in v['diagnostics'][0]['candidates'])
                for ob in v['diagnostics']:
                    if ob['native_utility_qualified'] or ob['action'] is not None or not ob['numeric_ca3_available'] or not ob['compact_temporal_diagnostics']['available']:
                        raise ValueError('native bridge diagnosis incomplete')
                    m=ob['compact_temporal_diagnostics'];norms.append(m['moment_l2']);tags.append(m['tagged_role_events']);diag+=1
            x,y=a['bridge'],a['unread_bridge'];assigned+=1;score_changed+=x['predictions'][0]['score']!=y['predictions'][0]['score']
            # No post-filtered comparison. Count actual measured slot/dose parity separately.
            dx=x['native_windows'][0]['deliveries'];dy=y['native_windows'][0]['deliveries']
            if len(dx)==len(dy) and all((u['tick'],u['zone'])==(v['tick'],v['zone']) and abs(u['dose']-v['dose'])<=.05*max(u['dose'],v['dose'],1e-12) for u,v in zip(dx,dy,strict=True)):
                matched+=1
        if total+r['train_ticks']!=r['physical_ticks']:raise ValueError('physical budget mismatch')
        rows.append(dict(seed=r['seed'],registered_vocab=r['registered_vocab'],physical_ticks=r['physical_ticks'],teach_ticks=r['train_ticks'],
                         actual_direct_deliveries=direct,source_fallback=fallback,actual_byte_joined_basal=joined,
                         positive_prefix_diagnostics=diag,actual_numeric_ca3=diag,tagged_role_events=sum(tags),
                         moment_l2_range=[min(norms),max(norms)],previous_positive_role_count=prefix_roles,
                         new_roles_after_boundary=new_roles,parity_cases=parity,assigned_unread=assigned,matched_unread=matched,
                         unread_score_changed=score_changed,empty=empty,natural_eos=nat_eos,content_correct=success))
    return rows
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.write_text(json.dumps(verify(a.paths),indent=2))
