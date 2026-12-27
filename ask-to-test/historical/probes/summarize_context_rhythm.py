import json,pathlib,collections
root=pathlib.Path('.')
cases=[];agg={}
for f in sorted(root.glob('lane1-rhythm-*.log')):
    lines=[json.loads(l) for l in f.read_text().splitlines() if l.startswith('{')]
    assert lines[-1]['status']=='complete', f
    p=lines[0]['protocol']; labels=p['labels']
    result=[l['result'] for l in lines if 'result' in l]
    null=[l['null'] for l in lines if 'null' in l]
    summaries=[]
    for gap in p['delays']:
        for kind,schedule in p['schedule'][str(gap)].items():
            rs=[r for r in result if r['delay']==gap and r['input']==kind and r['fit']=='matched']
            assert len(rs)==3 and all(r['attempted']==24 for r in rs)
            assert all(r['correct']==sum(t==y for t,y in zip(r['predictions'],labels)) for r in rs)
            fs=[r for r in result if r['delay']==gap and r['input']==kind and r['fit']=='frozen_zero']
            xs=[r for r in result if r['delay']==gap and r['input']==kind and r['fit']=='blank_transfer']
            ns=[r for r in null if r['delay']==gap and r['input']==kind]
            pred=[r['predictions'] for r in rs]
            jointly_correct=sum(all(pi[i]==y for pi in pred) for i,y in enumerate(labels))
            d=dict(delay=gap,input=kind,pulse_count=len(schedule),matched_correct=sum(r['correct'] for r in rs),
                attempted=sum(r['attempted'] for r in rs),eventful=sum(r['eventful'] for r in rs),
                gap_event_ticks=sum(r['gap_events'] for r in rs),frozen_correct=sum(r['correct'] for r in fs),
                blank_transfer_correct=sum(r['correct'] for r in xs),rotate_correct=next(r['correct'] for r in rs if r['policy']=='rotate'),
                all_three_correct=jointly_correct,null_correct=sum(r['correct'] for r in ns),null_attempted=sum(r['attempted'] for r in ns),null_actual_trials=3*len(ns))
            summaries.append(d)
            agg.setdefault(str(gap)+'/'+kind,collections.Counter()).update({k:v for k,v in d.items() if isinstance(v,int) and k not in ('delay','pulse_count')})
    cases.append(dict(protocol=p,summary=summaries,records=lines,restores=lines[-1]['exact_restores']))
assert len(cases)==4
report=dict(title='Native SLL context: timing of equal-dose neutral pulses',commit='22816b81c119e959197e725738e33077202fbba5',
    device='CPU only; three deterministic PV ordering policies', limitations=[
    'Synthetic eight-class cue/query; no production weights, generation, or language task.',
    'Same 24 test samples reused across rhythms, policies, and prior spacer experiment for matched comparison; not independent replication on fresh stimuli.',
    'Two seeds at 8 ticks, and only one seed/size at 16 ticks; no population inference.',
    'Every delay tick runs; no stimulus is not a stopped network.',
    'Four two-pulse rhythms have identical externally administered pulse count/intensity; internal spike trajectories differ.',
    'Matched local ridge trained on same jointly eventful position support for every schedule; frozen zero and blank_transfer are separate controls.',
    'Null uses three actual neutral trials per policy and expands each prediction over balanced eight labels.'],
    aggregate=agg,cases=cases,source=(root/'.colab-connector/pv_context_rhythm.py').read_text())
out=root/'lane1-pv-context-rhythm-2026-12-27.json'
out.write_text(json.dumps(report,indent=2))
for k,a in agg.items():print(k,dict(a))
print('exact restores',sum(c['restores'] for c in cases))
