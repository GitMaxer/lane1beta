"""Produce numerical public aggregates only. Raw sequences and pins stay private."""
from pathlib import Path
from collections import Counter
import argparse,json,re
import numpy as np


def measure(v):
    xx=[r['outcome'][0] for r in v['rows']]
    return dict(attempts=len(xx),complete=sum(x['complete'] for x in xx),first_correct=sum(x['prefix']>=1 for x in xx),
                two_token_prefix=sum(x['prefix']>=2 for x in xx),natural_eos=sum(x['native_eos'] for x in xx),ticks=v['ticks'])


def credits(a):
    return {(l['lesson'],r['position']):r for l in a['training'] for r in l['credit']}


def doses(a):
    return {(l['lesson'],w['position'],r['tick'],r['zone'],r['kind']):r for l in a['training'] for w in l['windows'] for r in w['deliveries'] if r['dose']>0}


def compare(a,b):
    ga,co=credits(a),credits(b);keys=ga.keys()&co.keys();updates=[(ga[k]['update'],co[k]['update']) for k in keys if ga[k]['update'] is not None and co[k]['update'] is not None]
    xa,xb=doses(a),doses(b);common=xa.keys()&xb.keys()
    return dict(common_update_slots=len(updates),requested_norm_matched=sum(abs(u['requested_norm']-v['requested_norm'])<=1e-6*max(1.,u['requested_norm']) for u,v in updates),
        actual_norm_matched=sum(abs(u['actual_norm']-v['actual_norm'])<=1e-6*max(1.,u['actual_norm']) for u,v in updates),
        max_absolute_actual_norm_difference=max((abs(u['actual_norm']-v['actual_norm']) for u,v in updates),default=None),
        different_alpha=sum(abs(u['alpha']-v['alpha'])>1e-7 for u,v in updates if 'alpha' in u and 'alpha' in v),
        genuine_roles=len(xa),control_roles=len(xb),common_role_slots=len(common),
        actual_role_dose_matched=sum(abs(xa[k]['actual_delta_norm']-xb[k]['actual_delta_norm'])<=1e-7*max(1.,xa[k]['actual_delta_norm']) for k in common),
        same_base=sum(xa[k]['base']==xb[k]['base'] for k in common),same_geometry=sum(xa[k]['geometry']==xb[k]['geometry'] for k in common))



def trajectory(before,after):
    a={r['case']:r['result']['rows'] for r in before['rows']};b={r['case']:r['result']['rows'] for r in after['rows']}
    d=[]
    for key in a.keys()&b.keys():
        for x,y in zip(a[key],b[key]):
            if x['position']!=y['position']:break
            if x['native_eventful'] and y['native_eventful']:
                u=np.frombuffer(bytes.fromhex(x['x']['data']),dtype=x['x']['dtype']).astype(float);v=np.frombuffer(bytes.fromhex(y['x']['data']),dtype=y['x']['dtype']).astype(float)
                d.append((x['position'],float(np.linalg.norm(u-v)),bool(np.array_equal(u,v)),x['selected']==y['selected']))
            if x['selected']!=y['selected']:break
    return dict(matched_prefix_coordinates=len(d),exact_coordinate_matches=sum(r[2] for r in d),same_next_winner=sum(r[3] for r in d),
                max_coordinate_l2=max((r[1] for r in d),default=None),mean_coordinate_l2=float(np.mean([r[1] for r in d])) if d else None)


def summarize(d):
    out=dict(status=d['status'],physical_ticks=d['physical_ticks'],cold_exact=d.get('cold_exact',False),parent_restored=d.get('parent_restored',False),bank_unchanged=d.get('bank_unchanged',False),arms={})
    if 'qualification' in d:out['qualification']=dict(completed=d['qualification']['completed'],cases=len(d['qualification']['cases']),ticks=d['qualification']['ticks'],previous_live_ticks=d['qualification'].get('previous_live_ticks',0))
    cal=d.get('calibration',[]);out['calibration']=dict(cases=len(cal),anchors=d.get('anchor_count',0),rank=d.get('anchor_rank',0),memory_bytes=d.get('anchor_bytes',0),
        phase_counts=dict(Counter(p for r in cal for p in r['phases'])),min_margin=min((m for r in cal for m in r['margins']),default=None),
        anchors_with_eligible_mass=sum(sum(m)>0 for r in cal for m in r['role_masses']))
    if 'calibration_read' in d:out['calibration_read']=measure(d['calibration_read'])
    for k in ('before_old_stock','before_old_typed','before_novel_typed'):
        if k in d:out[k]=measure(d[k])
    for mode,a in d['arms'].items():
        c=list(credits(a).values());u=[r['update'] for r in c if r['update'] is not None];h=[r for r in u if 'alpha' in r]
        ar=dict(lessons=len(a['training']),teach_ticks=sum(l['ticks'] for l in a['training']),native_updates=sum(l['updates'] for l in a['training']),
            positive_writes=sum(r['actual_norm']>0 for r in u),actual_write_norm_sum=sum(r['actual_norm'] for r in u),requested_write_norm_sum=sum(r['requested_norm'] for r in u),
            guarded_updates=len(h),bounded_updates=sum(r['alpha']<1-1e-7 for r in h),floor_violations=sum(r['floor_violations'] for r in h),
            min_post_margin=min((v for r in u for v in r['after']),default=None),final_positive_anchors=u[-1]['positive_after'] if u else None,
            teacher_margin_improved=sum(r['teacher_margin_after']>r['teacher_margin_before']+1e-7 for r in u),teacher_margin_positive=sum(r['teacher_margin_after']>0 for r in u),
            native_repr_delta_sum=sum(r['native_repr'] for r in c),native_temporal_delta_sum=sum(r['native_temporal'] for r in c),native_mesh_update_sum=sum(r['native_mesh'] for r in c),
            role_slots=sum(r['role_slots'] for r in c),role_tagged_slots=sum(r['role_tagged'] for r in c),delivered_role_norm=sum(sum(r['role_delivered']) for r in c),eligible_role_mass=sum(sum(r['role_eligible']) for r in c),
            teach_wall_seconds=sum(l['elapsed'] for l in a['training']),writer_seconds=sum(r['native_writer_seconds'] for r in u),guard_and_audit_seconds=sum(r['guard_and_audit_seconds'] for r in u),
            changed_tensor_count=sum(v['changed']>0 for v in a.get('synaptic_changes',{}).values()),tensor_count=len(a.get('synaptic_changes',{})),read_rollback_exact=a.get('read_rollback_exact',False),phase={})
        for p in ('onset','continuation','closure'):
            rr=[r for r in c if r['phase']==p];uu=[r['update'] for r in rr if r['update'] is not None]
            ar['phase'][p]=dict(updates=len(uu),guarded=sum('alpha' in r for r in uu),bounded=sum(r.get('alpha',1.)<1-1e-7 for r in uu),
                actual_norm=sum(r['actual_norm'] for r in uu),teacher_margin_improved=sum(r['teacher_margin_after']>r['teacher_margin_before']+1e-7 for r in uu),
                eligible_role_mass=sum(sum(r['role_eligible']) for r in rr))
        for k in ('old_typed','old_chart','novel_stock','novel_typed'):
            if k in a:ar[k]=measure(a[k])
        for k in ('fixed_old_typed','fixed_old_chart'):
            if k in a:ar[k]=dict(coordinates=len(a[k]),same_winner=sum(r['same_winner'] for r in a[k]),min_margin=min((r['margin'] for r in a[k]),default=None))
        if 'old_typed' in a and 'before_old_typed' in d:ar['old_typed_trajectory']=trajectory(d['before_old_typed'],a['old_typed'])
        out['arms'][mode]=ar
    if 'phase_guard' in d['arms']:
        out['comparisons']={m:compare(d['arms']['phase_guard'],d['arms'][m]) for m in ('stock','scalar_control','phase_sham') if m in d['arms']}
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('private',type=Path);p.add_argument('out',type=Path);a=p.parse_args()
    out=dict(base='3cc645e23753860629d31004186017ea1bd9859e',native={},refused_preflights=[])
    f=a.private/'tests.log'
    if f.exists():
        m=re.search(r'(\d+) passed',f.read_text());out['focused_regressions_passed']=int(m.group(1)) if m else None
    f=a.private/'blue-contract.json'
    if f.exists():out['blue_contract']=json.loads(f.read_text())
    f=a.private/'seed28461'/'28461.json'
    if f.exists():
        d=json.loads(f.read_text());out['independent_y575_requalification']=dict(status=d['status'],physical_ticks=d['physical_ticks'],speech_attempts=d['speech_attempts'],positive_C=d.get('held',{}).get('C',{}).get('all_complete',False))
    for f in sorted(a.private.glob('*-refused.json')):
        d=json.loads(f.read_text());out['refused_preflights'].append(dict(seed=d['seed'],status=d['status'],physical_ticks=d['physical_ticks'],competitive_arms=len(d.get('arms',{})),scope='full exact parent mismatch before competitive training'))
    for seed in (28461,28463):
        f=a.private/f'{seed}-native.json'
        if f.exists():out['native'][str(seed)]=summarize(json.loads(f.read_text()))
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
