"""Offline diagnostic audit of actual published role-window receipts.

No new native physics, decoder score reconstruction or GOA authority. Old
aggregate receipts omit per-tick energy; do not impute it. The bridge records
last observed local energy, but never authorizes future activity.
"""
from pathlib import Path
from hashlib import sha256
import argparse,json,math

def route_key(r):
    a=r['address']
    return r['zone'],a['record'],a['role'],r['tile'],r['geometry'],float(r['weight'])

def delivery_key(d):
    return d['zone'],d['record'],d['role'],d['tile'],d['geometry'],float(d['weight'])

def verify_record(r):
    route={route_key(x) for x in r['routes']}
    if len(route)!=len(r['routes']):raise ValueError('duplicate route')
    if not r['source'] or not r['lease'] or not r['ca3'] or type(r['revision']) is not int or type(r['epoch']) is not int:
        raise ValueError('missing lease/source identity')
    ds=r['first_deliveries']+r['second_deliveries']
    if (len({(d['tick'],d['zone']) for d in ds})!=len(ds) or any(
        delivery_key(d) not in route or not math.isfinite(d['dose']) or d['dose']<0 for d in ds)):
        raise ValueError('delivery provenance mismatch')
    frames=[f['tick'] for f in r['first_frames']]
    if not frames or frames!=list(range(frames[0],frames[-1]+1)):raise ValueError('first clock')
    if any(d['tick'] not in frames for d in r['first_deliveries']) or any(d['tick']<=frames[-1] for d in r['second_deliveries']):
        raise ValueError('first/second boundary')
    first={delivery_key(d) for d in r['first_deliveries'] if d['dose']>0}
    second={delivery_key(d) for d in r['second_deliveries'] if d['dose']>0}
    if ('direct_first' in r and r['direct_first']!=sum(d['dose']>0 for d in r['first_deliveries'])) or ('direct_second' in r and r['direct_second']!=sum(d['dose']>0 for d in r['second_deliveries'])):
        raise ValueError('positive dose count mismatch')
    if r['fallback'] or (len(second-first)==0)!=(len(r['second_new_roles'])==0):
        raise ValueError('role-session fallback or novelty mismatch')
    energy=None
    if r.get('prefix_diagnostic'):
        b=r['prefix_diagnostic']
        if b['source']!=r['source'] or b['lease']!=r['lease'] or b['revision']!=r['revision'] or b['epoch']!=r['epoch']:
            raise ValueError('foreign bridge')
        refs={(x['zone'],x['address']['record'],x['address']['role'],x['tile'],x['geometry_sha'],float(x['original_weight'])) for x in b['candidates']}
        if refs!=route or any(not x['lease_authorized'] for x in b['candidates']):
            raise ValueError('bridge route identity')
        if any(not x['next_naturally_active_unknown'] for x in b['candidates']):raise ValueError('predicted future route as fact')
        if b['native_utility_qualified'] or b['action'] is not None:raise ValueError('unexpected native inference')
        energies=[x['last_observed_energy'] for x in b['candidates'] if x['last_observed_energy'] is not None]
        if any(not math.isfinite(x) or not 0<=x<=1 for x in energies):raise ValueError('invalid energy')
        energy=min(energies) if energies else None
    return dict(first=first,second=second,unused=route-first,new=second-first,energy=energy,
                identity=tuple(r[k] for k in ('source','lease','revision','epoch','ca3','budget')))

def dose_match(r,s,tol=.05):
    a=r['second_deliveries'];b=s['second_deliveries']
    return len(a)==len(b) and all((x['tick'],x['zone'])==(y['tick'],y['zone'])
        and abs(x['dose']-y['dose'])<=tol*max(x['dose'],y['dose'],1e-12) for x,y in zip(a,b))

def max_relative_dose_error(r,s):
    if len(r['second_deliveries'])!=len(s['second_deliveries']):return None
    return max((abs(x['dose']-y['dose'])/max(x['dose'],y['dose'],1e-12) for x,y in zip(r['second_deliveries'],s['second_deliveries'])),default=0.)

def audit(paths):
    rows=[]
    for p in paths:
        raw=json.loads(p.read_bytes())
        for c in raw['cases']:
            arms=c['arms'];clock,obs=arms['clock'],arms['observe']
            if not c['exact_noop'] or any(clock[k]!=obs[k] for k in ('ticks','tokens','eos','exact','scores','features','mesh','counts')):
                raise ValueError('clock-observe parity')
            r=obs['records'][0];a=verify_record(r)
            details={}
            for name,b in arms.items():
                if name in ('clock','observe'):continue
                q=b['records'][0];z=verify_record(q)
                if z['identity']!=a['identity'] or q['first_frames']!=r['first_frames'] or q['first_deliveries']!=r['first_deliveries'] or q['routes']!=r['routes']:
                    raise ValueError('first prefix or lease drift')
                details[name]=dict(matched_dose=dose_match(r,q),max_relative_dose_error=max_relative_dose_error(r,q),score_changed=b['scores']!=clock['scores'],
                    mesh_changed=b['mesh']!=clock['mesh'],content_changed=(b['tokens'],b['eos'],b['exact'])!=(clock['tokens'],clock['eos'],clock['exact']),
                    second_new_roles=len(z['new']),new_over_clock=len(z['second']-a['second']),
                    observed_energy=z['energy'])
            rows.append(dict(seed=raw['seed'],lease=c['lease'],source_sha=r['source'],lease_sha=r['lease'],revision=r['revision'],
                  receipt_sha256=sha256(p.read_bytes()).hexdigest(),routes=len(r['routes']),prefix_positive=sum(d['dose']>0 for d in r['first_deliveries']),
                  unread_authorized=len(a['unused']),clock_second_new=len(a['new']),clock_content_correct=clock['exact'],
                  controls=details,no_eligible_unread=not bool(a['unused']),native_action=None,
                  blockers=['qualified_native_receiver_absent','no_paired_content_gain','future_natural_route_unknown']))
    return dict(rows=rows,queries=len(rows),unread_ineligible=sum(r['no_eligible_unread'] for r in rows),
                comparisons=sum(len(r['controls']) for r in rows),matched_dose=sum(x['matched_dose'] for r in rows for x in r['controls'].values()),
                max_relative_dose_error=max(x['max_relative_dose_error'] for r in rows for x in r['controls'].values() if x['max_relative_dose_error'] is not None),
                bridge_energy_observed=sum(any(x['observed_energy'] is not None for x in r['controls'].values()) for r in rows),
                controls_changed_scores=sum(x['score_changed'] for r in rows for x in r['controls'].values()),
                controls_changed_content=sum(x['content_changed'] for r in rows for x in r['controls'].values()),
                no_native_action=len(rows),new_native_ticks=0)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);a=p.parse_args()
    print(json.dumps(audit(a.paths),indent=2,allow_nan=False))
