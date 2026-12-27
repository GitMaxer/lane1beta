import json, pathlib, collections
root=pathlib.Path('.')
cases=[]
for f in sorted(root.glob('lane1-spacer-*.log')):
    lines=[json.loads(l) for l in f.read_text().splitlines() if l.startswith('{')]
    assert lines[-1]['status']=='complete', f
    p=lines[0]['protocol']
    result=[l['result'] for l in lines if 'result' in l]
    null=[l['null'] for l in lines if 'null' in l]
    labels=p['labels']
    summaries=[]
    for gap in p['delays']:
        for kind in (['blank'] if gap==0 else ['blank','active']):
            rs=[r for r in result if r['delay']==gap and r['input']==kind and r['fit']==kind]
            assert len(rs)==3 and all(r['attempted']==24 for r in rs)
            assert all(r['correct']==sum(t==y for t,y in zip(r['predictions'],labels)) for r in rs)
            frozen=[r for r in result if r['delay']==gap and r['input']==kind and r['fit']=='frozen_zero']
            ns=[r for r in null if r['delay']==gap and r['input']==kind]
            pred=[r['predictions'] for r in rs]
            jointly_correct=sum(all(ts[0]==y for ts in [(pi[i],) for pi in pred]) for i,y in enumerate(labels))
            d=dict(delay=gap,input=kind,matched_correct=sum(r['correct'] for r in rs),
                   attempted=sum(r['attempted'] for r in rs),eventful=sum(r['eventful'] for r in rs),
                   gap_event_ticks=sum(r['gap_events'] for r in rs),
                   frozen_correct=sum(r['correct'] for r in frozen),
                   rotate_correct=next(r['correct'] for r in rs if r['policy']=='rotate'),
                   all_three_correct=jointly_correct,
                   null_correct=sum(r['correct'] for r in ns),null_attempted=sum(r['attempted'] for r in ns),
                   null_actual_trials=3*len(ns))
            if gap>0:
                x='active' if kind=='blank' else 'blank'
                cross=[r for r in result if r['delay']==gap and r['input']==kind and r['fit']==x]
                d['cross_correct']=sum(r['correct'] for r in cross)
            summaries.append(d)
    cases.append(dict(protocol=p,summary=summaries,records=lines,restores=lines[-1]['exact_restores']))
assert len(cases)==3
agg={}
for c in cases:
    for s in c['summary']:
        k=str(s['delay'])+'/'+s['input']
        a=agg.setdefault(k,collections.Counter())
        a.update({k:v for k,v in s.items() if isinstance(v,int) and k!='delay'})
report=dict(title='Controlled neutral drive versus zero external input: native SLL context',commit='22816b81c119e959197e725738e33077202fbba5',
    device='CPU only; three deterministic PV ordering policies (not independent hardware samples)',
    limitations=['Synthetic eight-class cue/query; not language or production weights.',
      'Same 24 heldout cue/query pairs across three policies and delays per configuration; counts are correlated.',
      'Only two seeds, one tested at two sizes; descriptive counts, not population confidence intervals.',
      'Zero external input is not silent network; all intervening ticks execute.',
      'Readout fit at each delay/input has same joint eventful training position support, not same features; no learning during holdout.',
      'Null uses three actual neutral trials per policy and expands each prediction over balanced eight labels.',
      'Frozen zero-delay decoder is identical for both blank and active within a configuration.'],
    aggregate=agg,cases=cases,source=(root/'.colab-connector/pv_context_spacer.py').read_text())
out=root/'lane1-pv-active-spacer-controlled-2026-12-27.json'
out.write_text(json.dumps(report,indent=2))
for k,a in agg.items():print(k,dict(a))
print('exact restores',sum(c['restores'] for c in cases))
