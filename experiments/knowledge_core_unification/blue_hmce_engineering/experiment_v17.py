"""Frozen prospective source packet plus deterministic comparator fixture (not native evidence)."""
import base64,json
from pathlib import Path
from test_source_phase_factorial_v17 import T
from source_phase_factorial_v17 import *
def run():
    T.setUpClass();p=T.panel;t=T();matched=[t.complete(m,amounts=(.008,.006,.0055)if i==3 else(.0065,.0065,.0065),held_n=n,loseA=i==0)for i,(m,n)in enumerate(zip(ARMS,(0,8,8,24)))]
    good=factorial(T.acq,T.cal,matched);del matched
    bad=factorial(T.acq,T.cal,[t.complete(m,amounts=(.005,.005,.005)if i==3 else(.0065,.0065,.0065))for i,m in enumerate(ARMS)])
    src=dict(scope='prospective source registry only, public GPT2 actual tokenizer fixture; no teacher labels in source geometry',source_registry_sha=p.source_registry_sha,A_enrollment_sha=p.A_enrollment_sha,train_roster_sha=p.enrollment_sha,groups=dict(p.groups),sources=[dict(source_id=s.source_id,revision=s.revision,raw=s.raw.decode(),raw_sha=sha(s.raw),ids=s.ids,pieces=[base64.b64encode(x).decode()for x in s.pieces],category=s.category,split=s.split,ordered_refs=s.ordered_refs,pair=s.pair,role=s.role,facet=s.facet,grammar=s.grammar,source_sha=s.digest,geometry_key=s.geometry_key)for s in p.sources.values()])
    teach=dict(scope='ordinary teacher + independent scoring only, never source geometry or held input fit',teacher_table_sha=p.teacher_table_sha,teacher_schedule_sha=p.teacher_schedule_sha,unknown=list(p.unknown),targets=[asdict(x)for x in p.targets.values()],B_teaching_schedule=[dict(lesson_sha=l.digest,source_sha=l.source_sha,wave=l.wave,ordinal=l.ordinal,teacher_ids=l.teacher_ids,teacher_stream_sha=l.teacher_stream_sha)for l in p.lessons],A_gate=list(p.A),checkpoints={str(i):p.expected_panel(i)for i in range(4)})
    return src,teach,dict(scope='synthetic comparator fixture; planted outcome counts not scientific measurements or actual native effects',plan=T.plan.status(),fixture_seed_label_not_preregistered_native_seed=T.plan.seed,matched=good,unmatched=bad)
if __name__=='__main__':
    p=Path(__file__).with_name('results_v17');src,teach,r=run()
    for name,x in (('source_registry.json',src),('teacher_schedule_audit.json',teach),('fixture_comparator.json',r)):(p/name).write_text(json.dumps(x,indent=2,sort_keys=True)+'\n')
    print(json.dumps(dict(plan_sha=r['plan']['plan_sha'],sources=len(src['sources']),B_presentations=len(teach['B_teaching_schedule']),matched=r['matched']['matched_comparison'],underfill_refused=not r['unmatched']['matched_comparison'],fixture_only=True,native_activation=False),indent=2))
