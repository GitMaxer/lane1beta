"""Aggregate separate actual credit, retention and role-transfer controls."""
import argparse,collections,json,statistics
from pathlib import Path
from summarize import summary,armstat,pair_compare,train_geometry
def credit(r):
    eos=[x for x in r['updates'] if x['target']==50256 and 'prior_margin_before' in x];applied=[x for x in eos if x['applied']]
    delta=[x['prior_margin_after']-x['prior_margin_before'] for x in eos]
    return dict(seed=r['seed'],alpha=r.get('alpha',1.),restore_current=r.get('restore_current',False),physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],
                first_correct=sum(x['decision'][:1]==x['expect'][:1] for x in r['final']),completed=sum(x['correct'] for x in r['final']),n=len(r['final']),accepted=r['accepted'],
                final=[x['decision'] for x in r['final']],first=[(m['wave'],[x['decision'] for x in m['rows']]) for m in r['measurements']],
                eos_updates=len(eos),projected=len(applied),prior_margin_mean=sum(delta)/len(delta),prior_erosion_count=sum(x< -1e-5 for x in delta),prior_max_abs_dot=max(abs(x['prior_dot_after']) for x in eos),
                current_dot_ratio_mean=(sum(x['current_dot_ratio'] for x in applied)/len(applied) if applied and 'current_dot_ratio' in applied[0] else None),
                optimizer=sorted(set(x['optimizer'] for x in eos)),decay=sorted(set(x['decay'] for x in eos)))
def role(r):
    a={}
    for arm in ('stock','guard','memory_off','head','head_gain'):
        rows=[x for x in r['queries'] if x['arm']==arm]
        if not rows:continue
        v=armstat(rows);known=[x for x in rows if x['target'] is not None];neg=[x for x in rows if x['target'] is None]
        v['completed']=sum(x['decoder']==[x['target'],50256] for x in known)
        v['negative_eos_first']=sum(x['decoder'][:1]==[50256] for x in neg)
        a[arm]=v
    return dict(seed=r['seed'],eligible=r['eligible'],physical_ticks=r['physical_ticks'],training_ticks=r['training_ticks'],sll=r['sll'],owners=r['verified_owners'],public_calls=r['public_calls'],
                controls=credit(r['control']),post_controls=[x['decision'] for x in r.get('post_controls',[])],training=r.get('training'),arms=a,
                matched={x+'→'+y:pair_compare(r['queries'],x,y) for x,y in (('stock','guard'),('memory_off','guard'),('guard','head'),('guard','head_gain'))} if r['queries'] else {})
def run(d):
    head=json.loads((d/'headcal/live_175.json').read_text())['result'];h=summary(head);hc=head['head_calibration']
    h['head_calibration']={k:v for k,v in hc.items() if k not in ('teacher','post','valid')};h['head_calibration']['eligible']=sum(x['positive'] and x['fresh'] for x in hc['valid']);h['head_calibration']['actual_passes']=sum(x['correct'] for x in hc['post'])
    rr=json.loads((d/'retention.json').read_text())['result'];ret={k:v for k,v in rr.items() if k not in ('control','calibration','owners','groups')}
    ret['control_passed']=rr['calibration']['accepted'];ret['groups']=[dict(arm=g['arm'],hash=g['hash'],control=[dict(decision=x['decision'],finish=x['finish'],correct=x['correct'],features=x['rows'][0]['features'],input=x['rows'][0]['input']) for x in g['control']],role=[dict(target=x['target'],decoder=x['decoder'],score=x['distributions'][0]['target_score'],opposite=x['distributions'][0]['opposite_score'],eos=x['distributions'][0]['eos_score'],rank=x['distributions'][0]['rank']) for x in g['role']]) for g in rr['groups']]
    credits=[credit(json.loads(f.read_text())['result'])|{'file':f.name} for f in sorted(d.glob('credit_*.json')) if 'role' not in f.name and 'calibration' not in f.name and f.name!='credit_calibration.json']
    roles=[role(json.loads(f.read_text())['result']) for f in sorted(d.glob('credit_role_*.json'))]
    probe=json.loads((d/'restricted_probe.json').read_text())['runs'];restricted=[]
    for r in probe:
        ar={}
        for arm in ('stock','guard','memory_off','head','head_disjoint','head_gain'):
            a=[x for x in r['rows'] if x['arm']==arm];k=[x for x in a if x['target'] is not None];n=[x for x in a if x['target'] is None]
            ar[arm]=dict(known=len(k),negative=len(n),old_correct=sum(x['old_id']==x['target'] for x in k),new_correct=sum(x['new_id']==x['target'] for x in k),negative_shift=sum(x['old_id']!=x['new_id'] for x in n))
        restricted.append(dict(seed=r['seed'],common_delta_norm=r['common_delta_norm'],subset_match=r['subset_match'],arms=ar))
    totals=dict(physical_ticks=h['physical_ticks']+rr['physical_ticks']+sum(x['physical_ticks'] for x in credits+roles),training_ticks=h['training_ticks']+rr['training_ticks']+sum(x['training_ticks'] for x in credits+roles),
                sll=h['sll']+rr['sll']+sum(x['sll'] for x in credits+roles),owners=h['verified_owners']+rr['verified_owners']+sum(x['owners'] for x in credits+roles),
                public_calls=h['public_calls']+rr['public_calls']+sum(x['public_calls'] for x in credits+roles),teacher_calls=h['calibration']['teacher_calls']+hc['teacher_calls']+rr['calibration']['teacher_calls'],
                projection_commits=h['calibration']['projection_commits']+hc['projection_commits']+rr['calibration']['projection_commits'])
    out=dict(head_calibration=h,retention=ret,credits=credits,credit_roles=roles,restricted=restricted,total=totals,credit_selection=json.loads((d/'credit_calibration.json').read_text()))
    (d/'followups.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dir',required=True,type=Path);a=p.parse_args();run(a.dir)
