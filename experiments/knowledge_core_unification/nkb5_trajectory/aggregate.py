"""Publish numerical aggregates only; source pins, tokens and weights stay private."""
from pathlib import Path
import argparse,json,math
import numpy as np
from experiments.knowledge_core_unification.nkb4_phase.aggregate import compare,trajectory


def reads(v):
    out=dict(attempts=len(v['rows']),complete=sum(r['outcome']['complete'] for r in v['rows']),first=sum(r['outcome']['prefix']>=1 for r in v['rows']),natural_eos=sum(r['outcome']['native_eos'] for r in v['rows']),ticks=v['ticks'],qualified=sum(r['anchors']>0 for r in v['rows']),anchors=sum(r['anchors'] for r in v['rows']))
    return out


def separation(v):
    # Predeclared first FIT wording for each source, no selection by outcome.
    rows=[r for r in v['rows'] if r['case'].endswith('fit1')]
    if len(rows)!=2:return []
    out=[]
    for a,b in zip(rows[0]['result']['rows'],rows[1]['result']['rows']):
        if a['position']!=b['position'] or not a['native_eventful'] or not b['native_eventful']:break
        def vec(r):return np.frombuffer(bytes.fromhex(r['x']['data']),dtype=r['x']['dtype']).astype(float)
        x,y=vec(a),vec(b);den=np.linalg.norm(x)*np.linalg.norm(y)
        wa=rows[0]['windows'][a['position']];wb=rows[1]['windows'][b['position']]
        one={(r['tick'],r['zone'],r['kind']):r for r in wa['deliveries']};two={(r['tick'],r['zone'],r['kind']):r for r in wb['deliveries']};common=one.keys()&two.keys()
        fa={r['tick']:r for r in wa['frames']};fb={r['tick']:r for r in wb['frames']};fc=fa.keys()&fb.keys()
        out.append(dict(position=a['position'],cosine=float(x@y/den) if den else None,l2=float(np.linalg.norm(x-y)),same_coordinate=bool(np.array_equal(x,y)),same_winner=a['selected']==b['selected'],same_ca3=wa['ca3']==wb['ca3'],same_active_zones=wa['active']==wb['active'],delivery_slots=len(common),same_role_geometry=sum(one[k]['geometry']==two[k]['geometry'] for k in common),same_afferent=sum(one[k]['afferent']==two[k]['afferent'] for k in common),shared_frames=len(fc),same_spikes=sum(fa[k]['spikes']==fb[k]['spikes'] for k in fc),same_mesh=sum(fa[k]['mesh']==fb[k]['mesh'] for k in fc),same_source_tags=sum(fa[k]['final_source']==fb[k]['final_source'] for k in fc)))
        # Shared-prefix only: once native choices diverge, later trajectories
        # are no longer controlled by the same preceding content.
        if a['selected']!=b['selected']:break
    return out


def summarize(d):
    out=dict(status=d['status'],physical_ticks=d['physical_ticks'],cold_exact=d.get('cold_exact',False),parent_restored=d.get('parent_restored',False),bank_unchanged=d.get('bank_unchanged',False),ledger_ticks=sum(r['ticks'] for r in d['tick_ledger']),ledger_seconds=sum(r['seconds'] for r in d['tick_ledger']),arms={})
    if 'qualification' in d:out['qualification']=dict(completed=d['qualification']['completed'],cases=len(d['qualification']['cases']),ticks=d['qualification']['ticks'])
    for k in ('initial_fit','before_revised_fit','before_held'):
        if k in d:out[k]=reads(d[k])
    if 'before_held' in d:
        rows=d['before_held']['rows'];src=rows[0]['source']
        for k,r in (('revised',[r for r in rows if r['source']==src]),('stable',[r for r in rows if r['source']!=src])):out['before_held_'+k]=reads(dict(rows=r,ticks=sum(v['result']['report']['physical_ticks'] for v in r)))
    if 'initial_fit' in d:
        out['anchor_coordinate_bytes']=sum(len(r['x']['data'])//2 for v in d['initial_fit']['rows'] if v['anchors'] for r in v['result']['rows']);out['initial_source_separation']=separation(d['initial_fit']);out['continuation_relation_eligibility']={}
        sources=list(dict.fromkeys(r['source'] for r in d['initial_fit']['rows']))
        for k,src in zip(('revised','stable'),sources,strict=True):
            anchors=[v for r in d['initial_fit']['rows'] if r['source']==src and r['anchors'] for v in r['role_mass'][1:-1]];out['continuation_relation_eligibility'][k]=dict(positive=sum(v[1]>1e-10 for v in anchors),total=len(anchors),eligible_mass=sum(v[1] for v in anchors))
    if 'before_revised_fit' in d:
        out['post_revision_source_separation']=separation(d['before_revised_fit']);out['revision_only_trajectory']=trajectory(d['initial_fit'],d['before_revised_fit']);out['revision_by_source']={}
        sources=list(dict.fromkeys(r['source'] for r in d['initial_fit']['rows']))
        for k,src in zip(('revised','stable'),sources,strict=True):
            a=dict(rows=[r for r in d['initial_fit']['rows'] if r['source']==src]);b=dict(rows=[r for r in d['before_revised_fit']['rows'] if r['source']==src]);out['revision_by_source'][k]=trajectory(a,b)
    if 'revision' in d:out['revision']=d['revision'];out['revision_only_gate']=d.get('revision_only_gate')
    for mode,a in d['arms'].items():
        attempts=[v for l in a['lessons'] for v in l['attempts']];committed=[v for v in attempts if v.get('committed')];u=[r['update'] for v in attempts for r in v['credit'] if r['update'] is not None];uc=[r['update'] for v in committed for r in v['credit'] if r['update'] is not None]
        per=[]
        for l in a['lessons']:
            vals=[]
            for v in l['attempts']:
                updates=[r['update'] for r in v['credit'] if r['update'] is not None]
                vals.append(dict(scale=v['scale'],ticks=v['ticks'],updates=len(updates),positive_writes=sum(r['actual_norm']>0 for r in updates),write_norm=sum(r['actual_norm'] for r in updates),floor_violations=sum(r['floor_violations'] for r in updates),teacher_improved=sum(r['teacher_margin_after']>r['teacher_margin_before']+1e-7 for r in updates),released_slots=len(v['released']),release_writes=sum(bool(r.get('released')) for r in updates),gate=v.get('gate'),committed=v.get('committed',False),rollback_exact=v.get('rollback_exact'),probe=reads(v['probe']) if 'probe' in v else None,role_slots=sum(r['role_slots'] for r in v['credit']),tagged_slots=sum(r['role_tagged'] for r in v['credit']),elapsed=v['elapsed']))
            per.append(dict(kind=l['kind'],accepted=l['accepted'],attempts=vals))
        ar=dict(lessons=len(a['lessons']),committed_lessons=sum(l['accepted'] for l in a['lessons']),attempts=len(attempts),accepted_attempts=len(committed),rejected_attempts=sum(v.get('committed') is False for v in attempts),exact_rejected_rollbacks=sum(v.get('rollback_exact',False) for v in attempts),native_updates=len(u),committed_updates=len(uc),positive_committed_writes=sum(r['actual_norm']>0 for r in uc),attempted_write_norm=sum(r['actual_norm'] for r in u),committed_write_norm=sum(r['actual_norm'] for r in uc),teacher_margin_improved=sum(r['teacher_margin_after']>r['teacher_margin_before']+1e-7 for r in uc),floor_violations=sum(r['floor_violations'] for r in u),release_writes=sum(bool(r.get('released')) for r in u),committed_release_writes=sum(bool(r.get('released')) for r in uc),released_slots_attempted=sum(len(v['released']) for v in attempts),gate_passes=sum(v.get('gate',{}).get('accepted',False) for v in attempts),gate_changes_committed=sum(v.get('gate',{}).get('changed',0) for v in committed if v.get('gate',{}).get('accepted')),teach_ticks=sum(v['ticks'] for v in attempts),probe_ticks=sum(v.get('probe',{}).get('ticks',0) for v in attempts),writer_seconds=sum(r['native_writer_seconds'] for r in u),guard_audit_seconds=sum(r['guard_and_audit_seconds'] for r in u),differential_sweeps=sum(r.get('sweeps',0) for r in u),min_final_margin=min((m for r in uc for m in r['after']),default=None),read_rollback_exact=a.get('read_rollback_exact',False),per_lesson=per)
        if 'held' in a:
            ar['held']=reads(a['held']);rows=a['held']['rows'];source=rows[0]['source'];ar['held_revised']=reads(dict(rows=[r for r in rows if r['source']==source],ticks=sum(r['result']['report']['physical_ticks'] for r in rows if r['source']==source)));ar['held_stable']=reads(dict(rows=[r for r in rows if r['source']!=source],ticks=sum(r['result']['report']['physical_ticks'] for r in rows if r['source']!=source)))
        ar['synaptic_tensors_changed']=sum(r['changed']>0 for r in a.get('synaptic_changes',{}).values())
        if 'sll.projector' in a.get('synaptic_changes',{}):
            projector=a['synaptic_changes']['sll.projector'];ar['native_projector_net_l2']=projector['l2'];ar['native_projector_entries_changed']=projector['changed']
        if 'held' in a and 'before_held' in d:ar['held_trajectory_diagnostic']=trajectory(d['before_held'],a['held'])
        ar['final_positive_anchors_after_retained_write']=uc[-1]['positive_after'] if uc else None
        ar['min_positive_anchors_in_attempted_writes']=min((r['positive_after'] for r in u),default=None)
        ar['max_guard_rank']=max((r.get('rank',0) for r in u),default=0)
        ar['max_guard_radial_repair']=min((r.get('radial',1.) for r in u),default=1.)
        out['arms'][mode]=ar
    out['first_lesson_controls']={}
    for first,second in (('phase_guard','differential_open'),('trajectory_guard','evidence_release')):
        if first not in d['arms'] or second not in d['arms']:continue
        a=d['arms'][first]['lessons'][0]['attempts'];b=d['arms'][second]['lessons'][0]['attempts']
        if a and b:
            wrap=lambda r:dict(training=[dict(lesson=0,credit=r['credit'],windows=r['windows'])])
            out['first_lesson_controls'][first+'_vs_'+second]=compare(wrap(a[0]),wrap(b[0]))
    return out


def main():
    p=argparse.ArgumentParser();p.add_argument('private',type=Path);p.add_argument('out',type=Path);a=p.parse_args();out=dict(base='9499a96206f424f5c5bbfadcd1e4bb08b59b28b0',native={},refused=[])
    for seed in (28461,28463):
        f=a.private/f'{seed}-native.json'
        if f.exists():out['native'][str(seed)]=summarize(json.loads(f.read_text()))
    for f in sorted(a.private.glob('*-refused.json')):
        d=json.loads(f.read_text());out['refused'].append(dict(seed=d['seed'],physical_ticks=d['physical_ticks'],status=d['status'],completed_arms=sum('held' in a for a in d['arms'].values())))
    import re
    f=a.private/'tests.log'
    if f.exists():
        r=re.search(r'(\d+) passed',f.read_text());out['focused_regressions_passed']=int(r.group(1)) if r else None
    f=a.private/'verify-inputs.log'
    if f.exists():out['source_tokenizer_pins_exact']=f.read_text().strip()=='Source and tokenizer pins exact'
    f=a.private/'blue-contract.json'
    if f.exists():
        evidence=json.loads(f.read_text());out['blue_contract']={k:evidence[k] for k in ('exact_pins','bridge_compatible','physical_ticks','scope')}
    a.out.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main()
