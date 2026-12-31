"""Actual Y295 trace provenance diagnostic; source-local alternative on copies only."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack,pack,ARMS
from ..y295.credit_audit import proposed
from .attribution import Attribution

def run(d):
    c=d['capture'];m=c['manifest'];seed=m['seed']
    if c['status']!='complete':return dict(seed=seed,status=c['status'],no_live_update=True)
    anatomy={k:unpack(m['anatomy'][k]) for k in ('zone','recurrent')};rate=m['anatomy']['learning_rate']
    out={};partition_error=0.;native_update_max=0.;trace_coordinates=0
    for arm in ARMS:
        banks={};weights={k:unpack(v) for k,v in m['initial_weights'].items()};out[arm]={}
        for phase in ('old','new'):
            v=c['arms'][arm][phase];events=[];copies=[];observations=0
            for r in v['training']:
                source=r['source'];start={k:unpack(r['trace_start'][k]) for k in ('zone','recurrent')};fresh={k:Attribution(a) for k,a in start.items()}
                for k,a in start.items():
                    if k not in banks:banks[k]=Attribution(a)
                    else:np.testing.assert_array_equal(banks[k].previous.astype('<f4'),a)
                for i,frame in enumerate(r['frames']):
                    observed={k:unpack(frame['current_trace'][k]) for k in ('zone','recurrent')}
                    full={};lesson={}
                    for k,a in observed.items():
                        full[k]=banks[k].step(source,a);lesson[k]=fresh[k].step(source,a)
                        partition_error=max(partition_error,full[k]['max_partition_error'],lesson[k]['max_partition_error']);trace_coordinates+=a.size
                    observations+=1
                    if i!=r['first']:continue
                    total=sum(float(np.sum(x)) for x in observed.values());owns=sum(float(np.sum(full[k]['source_trace'])) for k in observed);now=sum(float(np.sum(lesson[k]['source_trace'])) for k in observed)
                    events.append(dict(source=source,tick=frame['tick'],total=total,source_owned=owns,current_lesson=now,source_owned_fraction=owns/max(total,1e-30),lesson_fraction=now/max(total,1e-30),saturated=int(sum(np.count_nonzero(a==8.) for a in observed.values()))))
                    u=r['update']
                    if u is None:continue
                    assert u['tick']==frame['tick'] and frame['f_mod']>0 and frame['phase']=='awake'
                    credit=unpack(u['credit']);deltas={'native':[],'source':[],'lesson':[]}
                    for k,tr in (('zone','zonal_trace'),('recurrent','recurrent_trace')):
                        a=observed[k];np.testing.assert_array_equal(a,unpack(u[tr]));before=weights[k];after=unpack(u['after_weights'][k])
                        assert pack(before)['sha256']==u['before'][k] and pack(after)['sha256']==u['after'][k]
                        for mode,t in [('native',a),('source',full[k]['source_trace']),('lesson',lesson[k]['source_trace'])]:
                            target=proposed(before,t,anatomy[k],credit,rate,frame['f_mod'],frame['da'],1. if k=='zone' else frame['nmda'])
                            assert np.array_equal(before>0,target>0)
                            if mode=='native':
                                native_update_max=max(native_update_max,float(np.max(abs(target-after))));np.testing.assert_allclose(target,after,atol=2e-7,rtol=1e-6);delta=after-before
                            else:delta=target-before
                            deltas[mode].append(delta.ravel().astype(float))
                        weights[k]=after
                    a=np.concatenate(deltas['native']);stats={}
                    for mode in ('source','lesson'):
                        b=np.concatenate(deltas[mode]);na,nb=float(np.linalg.norm(a)),float(np.linalg.norm(b))
                        stats[mode]=dict(copy_update_norm=nb,relative_to_native=nb/na if na>0 else None,difference_norm=float(np.linalg.norm(a-b)),cosine=float(a@b/(na*nb)) if na>0 and nb>0 else None)
                    copies.append(dict(stimulus_source=source,tick=u['tick'],native_update_norm=float(np.linalg.norm(a)),**stats))
            for k,vv in v['weights'].items():np.testing.assert_array_equal(weights[k],unpack(vv))
            total=sum(e['total'] for e in events)
            out[arm][phase]=dict(ticks=observations,events=events,copies=copies,source_fraction=sum(e['source_owned'] for e in events)/max(total,1e-30),lesson_fraction=sum(e['current_lesson'] for e in events)/max(total,1e-30))
    return dict(seed=seed,status='diagnostic',trace_coordinate_checks=trace_coordinates,max_partition_error=partition_error,max_native_update_reproduction_delta=native_update_max,arms=out,no_live_update=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],[(a,p,v['source_fraction'],v['lesson_fraction'],len(v['copies'])) for a,ph in r.get('arms',{}).items() for p,v in ph.items()])
if __name__=='__main__':main()
