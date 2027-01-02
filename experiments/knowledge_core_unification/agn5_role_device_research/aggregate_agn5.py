"""Deterministic aggregate of completed compact AGN5 receipts. Failed or quick
smokes are excluded. Physical integrated ticks, mathematical proposals and
selected posthoc trajectories are reported separately.
"""
from __future__ import annotations
import argparse,json,lzma,collections,statistics
from pathlib import Path

def read(p):return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())
def num(x):return float(x)
def med(v):return statistics.median(v) if v else None
def mean(v):return sum(v)/len(v) if v else None
def arm_counts(rows):
 c=collections.defaultdict(collections.Counter)
 for r in rows:
    for m,v in r['arms'].items():
        n=c[m];n['pairs']+=1;n['distinct']+=int(v['bits']>0);n['equal_count_distinct']+=int(v['bits']>0 and v['eq_count']);n['bits']+=int(v['bits']);n['neutral_bits']+=int(v['neutral_bits']);n['mesh_distinct']+=int(v['mesh_changed']);n['count_drift']+=abs(v['spikes_a']-v['spikes_b'])
 return {k:dict(v) for k,v in c.items()}
def generic(xs):
 rows=collections.defaultdict(list);align=collections.defaultdict(list)
 for x in xs:
    for ph in x['phases']:
        for r in ph.get('pairs',[]):rows[r.get('cohort','HELD')].append(r)
        for g in ph.get('groups',[]):
            rows['HELD'].extend(g['rows']);
            for m,v in g['arms'].items():
                for name,rs in v.items():align[(m,name)].extend(rs)
 return dict(cohorts={m:arm_counts(rs) for m,rs in rows.items()},alignment={m+' '+k:dict(count=len(rs),cosine=mean([x['cosine'] for x in rs]),equal_count_comparisons=sum(x['equal_count_both'] for x in rs),equal_count_cosine=mean([x['cosine'] for x in rs if x['equal_count_both']])) for (m,k),rs in align.items()})
def credit(xs):
 panels=collections.defaultdict(list);ret=collections.defaultdict(list);learn=[]
 for x in xs:
    learn.extend([dict(seed=x['seed'],**v) for v in x['learn']]);
    for p in x['panels']:
        for ph in p['phases']:panels[p['cohort']].extend(ph['pairs']);ret[p['cohort']].extend(ph['retention'])
 return dict(cohorts={k:arm_counts(v) for k,v in panels.items()},learning=learn,retention={k:dict(assigned=len(v),A_B_exact=sum(x['A_B_spike_hamming']==0 for x in v),A_unprotected_exact=sum(x['A_unprotected_hamming']==0 for x in v),A_permuted_exact=sum(x['A_permuted_hamming']==0 for x in v),A_B_mesh_exact=sum(x['A_B_mesh_exact'] for x in v)) for k,v in ret.items()})
def screen(xs,native=False):
 if native:
    rows=[r for x in xs for ph in x['phases'] for r in ph['checks']];states=[s for r in rows for s in r['local']];f=[s['math_ns_full'] for s in states];g=[s['math_ns_screen'] for s in states]
    return dict(checks=len(rows),exact=sum(r['exact'] for r in rows),states=len(states),skipped=sum(s['screen_skipped'] for s in states),changed_nonzero=sum(s['predicted_bits']>0 for s in states),math_ratio=sum(f)/max(sum(g),1),physical_ratio=sum(r['physical_ns_full'] for r in rows)/max(sum(r['physical_ns_screen'] for r in rows),1),cohorts=generic(xs)['cohorts'])
 states=[s for x in xs for ph in x['phases'] for s in ph['states']];f=[s['direct_ns'] for s in states];g=[s['screened_ns'] for s in states]
 return dict(states=len(states),exact=sum(s['exact'] for s in states),skipped=sum(s['screen_skipped'] for s in states),full_math_evals=sum(s['math_evals_full'] for s in states),screen_math_evals=sum(s['math_evals_screened'] for s in states),median_full_ns=med(f),median_screen_ns=med(g),math_ratio=sum(f)/max(sum(g),1))
def replay(xs):
 rows=[r for x in xs for ph in x['phases'] for r in ph['pairs']];return dict(assigned=len(rows),distinct=sum(r['actual_role']['spike_hamming']>0 for r in rows),full_direction_swap=sum(r['full_direction_swap'] for r in rows),equal_count_swap=sum(r['full_equal_count_swap'] for r in rows),strict_same_angle_equal_count=sum(r['full_equal_count_same_angle_swap'] for r in rows),closer_both=sum(r['closer_both'] for r in rows))
def trajectory(xs):
 rows=[r for x in xs for r in x['rows']];rs=[r for r in rows if r['full_equal_count_initial_swap']];return dict(assigned=len(rows),qualified=len(rs),strict=sum(r['strict_equal_angle'] for r in rs),offsets=[dict(offset=i,mesh_distinct=sum(not r['actual_role'][i]['mesh_exact'] for r in rs),cross_over=sum(r['replay_A_to_B'][i]['mesh_exact'] and r['replay_B_to_A'][i]['mesh_exact'] for r in rs),median_normalized_l2=med([r['actual_role'][i]['normalized_l2'] for r in rs]),spike_distinct=sum(r['actual_role'][i]['spike_hamming']>0 for r in rs)) for i in range(9)])
def device(xs):
 c=collections.defaultdict(list)
 for x in xs:
    rows=[p for ph in x['phases'] for p in ph['role_pairs']];counts=collections.Counter();eq=collections.Counter()
    for r in rows:
        for m,v in r['arms'].items():counts[m]+=int(v['counts']['whole_spike_changed']>0)
    c[(x['seed'],x['columns'],x['neurons'],int(x['stochastic']))].append(dict(device=x['device'],ticks=x['actual_ticks'],pairs=len(rows),distinct=dict(counts),source_sha=x['source_sha'],cue_sha=x['cue_sha'],weight_sha=x['native_weight_sha'],device_receipt=x.get('device_receipt'),torch_version=x.get('torch_version'),wall_seconds=x.get('wall_seconds')))
 return dict(paired=[dict(seed=k[0],shape=list(k[1:3]),stochastic=bool(k[3]),runs=v,source_same=len({x['source_sha'] for x in v})==1,cue_same=len({x['cue_sha'] for x in v})==1,weight_same=len({x['weight_sha'] for x in v})==1) for k,v in sorted(c.items())])
def kind(name):
 for prefix,k in [('device_scan_','device'),('contact_scan_','contact'),('contact_context_','context'),('nullspace_scan_','null'),('search_scan_','search'),('screen_native_','screennative'),('screen_bench_','screen'),('search_replay_','replay'),('search_context_','searchcontext'),('feasible_scan_','feasible'),('global_event_scan_','global'),('credit_scan_','credit'),('search_trajectory_','trajectory'),('branchwise_scan_','branchwise')]:
    if name.startswith(prefix):return k
 return name.split('_')[0]
def aggregate(paths):
 by=collections.defaultdict(list);f=[];ticks=collections.Counter();seen=set()
 for p in sorted(paths,key=lambda v:v.name):
    if 'quick' in p.name:continue
    x=read(p);k=kind(p.name);device_name=str(x['device']).split(':')[0];key=(k,x['seed'],x['columns'],x['neurons'],device_name,bool(x.get('stochastic',False)))
    if key in seen:raise ValueError('duplicate complete receipt '+str(key))
    seen.add(key);ticks[device_name]+=x['actual_ticks'];by[(k,device_name)].append(x);f.append(dict(file=p.name,kind=k,device=device_name,ticks=x['actual_ticks'],seed=x['seed'],shape=[x['columns'],x['neurons']]))
 out={}
 for (k,d),xs in sorted(by.items()):
    fn=credit if k=='credit' else replay if k=='replay' else trajectory if k=='trajectory' else device if k=='device' else screen if k=='screen' else (lambda xs:screen(xs,True)) if k=='screennative' else generic
    o=fn(xs);o.update(runs=len(xs),ticks=sum(x['actual_ticks'] for x in xs),seeds=[x['seed'] for x in xs]);
    if k=='contact':o['cal_qualified']=sum(x['cal_qualified'] for x in xs);o['selected']={str(x['seed']):x['selected'] for x in xs}
    if k=='null':
        ss=[s for x in xs for ph in x['phases'] for s in ph['energies']];o['null_energy_fraction']=sum(s['null_energy'] for s in ss)/max(sum(s['null_energy']+s['parallel_energy'] for s in ss),1e-30);o['max_native_dot_residual']=max(s['native_dot_residual'] for s in ss)
    if k=='global':o['diagnostic_typed_forks']=sum(x['diagnostic_extra_typed_forks'] for x in xs)
    out[k+' '+d]=o
 dx=[x for (k,d),xs in by.items() if k=='device' for x in xs]
 return dict(complete_receipts=len(f),ticks_by_device=dict(ticks),total_actual_ticks=sum(ticks.values()),receipts=f,groups=out,device_pairs=device(dx)['paired'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(aggregate(a.paths),sort_keys=True,allow_nan=False,indent=2)+'\n')
