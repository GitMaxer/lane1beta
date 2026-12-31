"""Actual Y295 admitted credit receipts, fixed upstream one-event diagnostic only."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y295.native import unpack,pack,ARMS
from ..y295.credit_audit import proposed
from ..y307.attribution import Attribution
from .local import forward,tangent,matched_dose

def run(d):
    c=d['capture'];m=c['manifest'];seed=m['seed']
    if c['status']!='complete':return dict(seed=seed,status=c['status'],no_live_update=True)
    t={k:unpack(m['anatomy'][k]) for k in ('zone','recurrent')};rate=m['anatomy']['learning_rate'];retention=m['anatomy']['base_retention'];B=unpack(c['decoder']['B']);bias=unpack(c['decoder']['b']);truth=m['truth']
    out={};max_error=0.;source_mismatch=0;coords=0
    def loss(x,target):return float(.5*np.mean((x.astype(float)@B+bias-target)**2))
    for arm in ARMS:
        banks={};weights={k:unpack(v) for k,v in m['initial_weights'].items()};out[arm]={}
        for phase in ('old','new'):
            v=c['arms'][arm][phase];events=[]
            for r in v['training']:
                source=r['source'];start={k:unpack(r['trace_start'][k]) for k in ('zone','recurrent')};fresh={k:Attribution(a) for k,a in start.items()}
                for k,a in start.items():
                    if k not in banks:banks[k]=Attribution(a)
                    else:np.testing.assert_array_equal(banks[k].previous.astype('<f4'),a)
                for i,frame in enumerate(r['frames']):
                    observed={k:unpack(frame['current_trace'][k]) for k in ('zone','recurrent')};owned={k:banks[k].step(source,a) for k,a in observed.items()};lesson={k:fresh[k].step(source,a) for k,a in observed.items()}
                    u=r['update']
                    if i!=r['first'] or u is None:continue
                    p=u['physical'];prior=unpack(p['prior']);spikes=unpack(p['spikes']);z=unpack(p['zone_weights']);cs=unpack(p['zone_state']);ng=unpack(p['ne_gain']);actual_src=unpack(p['final_source'])
                    def calc(ww):return forward(prior,spikes,z,cs,p['ach'],p['p_release'],ng,t['zone'],t['recurrent'],ww['zone'],ww['recurrent'],retention)
                    before=calc(weights);a,src,zone,rec,_,_=before;actual=unpack(r['raw'])[i];err=float(np.max(abs(a-actual)));max_error=max(max_error,err);np.testing.assert_allclose(a,actual,atol=2e-6,rtol=0.);coords+=len(a)
                    # Source disagreements allowed only in genuinely near-tied finite-precision branch selection.
                    mismatch=src!=actual_src;amb=(abs(zone.max(0)-rec)<=2e-6)|(abs(zone[0]-zone[1])<=2e-6)|(a<=2e-6)
                    assert not np.any(mismatch&~amb);source_mismatch+=int(mismatch.sum())
                    teacher=u['teacher'];assigned=np.array(truth[teacher]['target']);correct=np.array(truth[source]['target']);grad=(assigned-(a.astype(float)@B+bias))@B.T
                    credit=unpack(u['credit']);delta={};alternatives={k:{} for k in ('native','source','lesson')}
                    for k,tr in (('zone','zonal_trace'),('recurrent','recurrent_trace')):
                        prev=weights[k];after=unpack(u['after_weights'][k]);assert pack(prev)['sha256']==u['before'][k] and pack(after)['sha256']==u['after'][k]
                        np.testing.assert_array_equal(observed[k],unpack(u[tr]));actual_check=proposed(prev,observed[k],t[k],credit,rate,frame['f_mod'],frame['da'],1. if k=='zone' else frame['nmda'])
                        np.testing.assert_allclose(actual_check,after,atol=2e-7,rtol=1e-6)
                        alternatives['native'][k]=after
                        alternatives['source'][k]=proposed(prev,owned[k]['source_trace'],t[k],credit,rate,frame['f_mod'],frame['da'],1. if k=='zone' else frame['nmda'])
                        alternatives['lesson'][k]=proposed(prev,lesson[k]['source_trace'],t[k],credit,rate,frame['f_mod'],frame['da'],1. if k=='zone' else frame['nmda'])
                    dz,dr,n=tangent(grad,prior,spikes,t['zone'],t['recurrent'],weights['zone'],weights['recurrent'],before)
                    q,s,dose,dosematch=matched_dose(weights['zone'],weights['recurrent'],dz,dr,u['delta']);alternatives['matched_tangent']=dict(zone=q,recurrent=s)
                    prior_loss=dict(assigned=loss(a,assigned),true_source=loss(a,correct));post={}
                    for mode,ww in alternatives.items():
                        v0=calc(ww)[0];progress=float(np.sum(dz*(ww['zone'].astype(float)-weights['zone']))+np.sum(dr*(ww['recurrent'].astype(float)-weights['recurrent'])))
                        post[mode]=dict(assigned_loss=loss(v0,assigned),true_source_loss=loss(v0,correct),descent_tangent_dot=progress,max_fixed_state_delta=float(np.max(abs(v0-a))))
                    events.append(dict(source=source,tick=u['tick'],teacher=teacher,pre=prior_loss,post=post,unique_unsaturated_cells=n,matched_copy_dose=dose,actual_native_dose=u['delta'],dose_matched=dosematch))
                    weights=alternatives['native']
            for k,ww in c['arms'][arm][phase]['weights'].items():np.testing.assert_array_equal(weights[k],unpack(ww))
            out[arm][phase]=dict(events=events,counts={mode:dict(assigned_loss_reduced=sum(e['post'][mode]['assigned_loss']<e['pre']['assigned']-1e-12 for e in events),true_loss_reduced=sum(e['post'][mode]['true_source_loss']<e['pre']['true_source']-1e-12 for e in events)) for mode in ('native','source','lesson','matched_tangent')})
    return dict(seed=seed,status='diagnostic',fixed_event_coordinates=coords,max_physical_reconstruction_error=max_error,source_near_tie_mismatches=source_mismatch,arms=out,no_live_update=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[run(json.loads(f.read_text())) for f in a.paths];a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],[(a,p,v['counts']) for a,ph in r.get('arms',{}).items() for p,v in ph.items()])
if __name__=='__main__':main()
