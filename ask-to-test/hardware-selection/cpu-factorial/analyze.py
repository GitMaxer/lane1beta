"""Recompute exact mixed CPU realized tape and full raw score/physical effects."""
import collections,gzip,json
from pathlib import Path
import numpy as np
p=Path(__file__).parent
rows=[json.loads(l)for l in gzip.open(p/'seed83.jsonl.gz','rt')]
assert rows[-1]['status']=='completed'
proof=next(r for r in rows if r['stage']=='acquired_A')
assert proof['n_acquired']>=3 and proof['heldout_acquired']>=1 and proof['exact_restore']
def flatten(x):return np.asarray(x).reshape(-1)
def physdiff(a,b):
    if len(a['phys'])!=len(b['phys']):return {'matched_receipts':False}
    v={'matched_receipts':True,'raw_threshold_flips':0,'actual_spike_flips':0,'neuron_steps_different_spikes':0,'voltage_max_abs':0.,'threshold_max_abs':0.,'neuron_values':0}
    for x,y in zip(a['phys'],b['phys']):
        assert (x['owner'],x['tick'])==(y['owner'],y['tick'])
        u=x['output_values'];w=y['output_values']
        a_v=flatten(u['v_s_pre_reset']);b_v=flatten(w['v_s_pre_reset'])
        a_t=flatten(u['theta_eff']);b_t=flatten(w['theta_eff'])
        v['raw_threshold_flips']+=int(np.sum((a_v>a_t)!=(b_v>b_t)))
        s=int(np.sum(flatten(u['s'])!=flatten(w['s'])));v['actual_spike_flips']+=s
        v['neuron_steps_different_spikes']+=int(s>0)
        v['neuron_values']+=len(a_v)
        v['voltage_max_abs']=max(v['voltage_max_abs'],float(np.max(np.abs(a_v-b_v))))
        v['threshold_max_abs']=max(v['threshold_max_abs'],float(np.max(np.abs(a_t-b_t))))
    fa,fb=a['result']['frames'],b['result']['frames']
    assert [r['tick']for r in fa]==[r['tick']for r in fb]
    v['returned_mesh_frames_different']=sum(x['mesh_sha']!=y['mesh_sha']for x,y in zip(fa,fb))
    v['returned_mesh_elements_different']=sum(int(np.sum(flatten(x['mesh'])!=flatten(y['mesh'])))for x,y in zip(fa,fb))
    return v
out={'source':rows[0],'A_proof':{'n_acquired':proof['n_acquired'],'heldout_acquired':proof['heldout_acquired'],'identities':[r['case_id']for r in proof['rows']if r['exact_eos']]},'cases':{}}
for s in (r for r in rows if r['stage']=='stock_vs_stable'):
    key=s['case'];arms={r['arm']:r for r in rows if r['stage']=='actual_factor_arm'and r['case']==key}
    partials=[r for r in rows if r['stage']in('path_split','factor_partial')and r['case']==key]
    summary=next((r for r in rows if r['stage']=='factor_summary'and r['case']==key),None)
    r={'same_stock_stable_decision':s['same_actual_decision'],'arms':sorted(arms),'partial':[x['reason']for x in partials]}
    if summary is None:out['cases'][key]=r;continue
    for target,source in (('00','record_00'),('11','record_11')):
        assert arms[target]['result']==arms[source]['result'] and arms[target]['phys']==arms[source]['phys']
    for code in ('00','10','01','11'):
        a=arms[code];assert a['owner_exact'] and a['result']['eventful']
        values=np.asarray(a['result']['score_values'],dtype=np.float64);assert len(values)==50257
        order=np.sort(values)[-2:]
        assert abs(float(order[1]-order[0])-a['result']['full_rank'][0]['top2_margin'])<1e-6
        assert int(values.argmax())==a['result']['decision_ids'][0]
        for x,b,o in zip(a['draws'],arms['record_00']['draws'],arms['record_11']['draws']):
            assert x['key']==b['key']==o['key']
            sd=code[0] if x['key'][2]=='basal_bernoulli' else code[1]
            assert x['value']==(b if sd=='0' else o)['value']
    z={k:np.asarray(arms[k]['result']['score_values'],dtype=np.float64)for k in('00','10','01','11')}
    d=lambda a,b:float(np.abs(z[a]-z[b]).max())
    computed={'delta_B_given_O0':d('10','00'),'delta_O_given_B0':d('01','00'),'delta_B_given_O1':d('11','01'),'delta_O_given_B1':d('11','10'),'joint_delta':d('11','00'),'interaction_Linf':float(np.abs(z['11']-z['10']-z['01']+z['00']).max())}
    assert all(abs(computed[k]-summary[k])<1e-12 for k in computed)
    native_alt_diff=collections.Counter()
    for x,y in zip(arms['record_00']['draws'],arms['record_11']['draws']):
        native_alt_diff[x['key'][2]]+=int(np.sum(flatten(x['value'])!=flatten(y['value'])))
    r.update(computed,recorded_stream_scalar_differences=dict(native_alt_diff),
        winners=summary['winners'],native_top2_margins=summary['native_top2_margins'],
        actual_physics={k:physdiff(arms['00'],arms[k])for k in('10','01','11')},
        all_factor_winner_same=all(v==summary['winners']['00']for v in summary['winners'].values()),
        sufficient_score_margin_certificate={k:summary['native_top2_margins']['00']>2*d(k,'00')for k in('10','01','11')})
    out['cases'][key]=r
print(json.dumps(out,indent=2))
