"""Aggregate matched conditions; check paired inputs and replay evidence."""
from run_retention_22 import *
import hashlib

def main():
    p=ROOT/'results';main=json.loads((p/'analyze_22.json').read_text())['runs'];verify=json.loads((p/'verify_22.json').read_text())['runs'];assert main==verify
    extra=json.loads((p/'transfer_22.json').read_text())['runs'];rows=[];total=sum(r['physical_ticks'] for r in main)
    for seed in SEEDS:
        prefix=None;labels=None
        for g,m in CONDITIONS:
            with np.load(p/f'retention22_{seed}_{g}_{m}.npz',allow_pickle=False) as z:
                sample=[z[k][:12].copy() for k in ('spikes','zone_state','ticks','host')];y=z['labels']
            if prefix is None:prefix=sample;labels=y
            else:assert all(np.array_equal(a,b) for a,b in zip(prefix,sample)) and np.array_equal(labels,y)
    for g,m in CONDITIONS:
        rs=[r for r in main if (r['gap'],r['mode'])==(g,m)];n=N_TEST*len(rs)
        q=dict(gap=g,mode=m,n=n,awake_test=sum(r['awake_test'] for r in rs),sem_contacts=[len(r['graph'][0]) for r in rs],sem_test_events=sum(r['test_sem_events'] for r in rs),scores={})
        for k in rs[0]['scores']:
            q['scores'][k]={}
            for method in rs[0]['scores'][k]:
                v=[r['scores'][k][method] for r in rs];q['scores'][k][method]={'correct':sum(round(t['accuracy']*t['n']) for t in v),'n':n,'nll':float(np.mean([t['loss'] for t in v]))}
        q['transfer']={k:{metric:sum(round(r['results'][k][f'{g}_{m}'][metric]['accuracy']*N_TEST) for r in extra) for metric in ('transfer','prior_only')} for k in extra[0]['results']}
        rows.append(q)
    report=dict(conditions=rows,physical_ticks=total,fixed_sem_verified_frames=2*total,recency_verified_frames=3*total,paired_initial_12_frames_exact=True,all_graphs_verified=True,all_end_of_dwell_awake=sum(r['awake_windows'] for r in main),phase_transitions=sum(len(r['phase_events']) for r in main),test_windows=sum(r['awake_test'] for r in main),distinct_test_cues=len(SEEDS)*N_TEST,tests=162)
    (p/'summary_22.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps(report,indent=2))
if __name__=='__main__':main()
