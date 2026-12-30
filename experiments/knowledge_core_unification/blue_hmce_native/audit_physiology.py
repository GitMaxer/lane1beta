#!/usr/bin/env python3
"""Independent exact physical chemistry/active-state receipt audit, correlational.

All tensor hashes rechecked; states are actual *post-tick* stored values,
not effective pre-reset neuron threshold. No inferred causal intervention.
"""
import argparse,collections,gzip,json
from pathlib import Path
import numpy as np
from audit_native_v2 import unpack,req
FIELDS=('v_s','v_d','v_a','theta','ca','energy','ado_i','refr','last_i_ff','last_i_fb','last_i_inh_soma','last_i_inh_apical')

def receipt(r,active,tick,spike_receipt):
    g=r['applied_mesh_chemistry'];chem={}
    if g is not None:
        req(g['tick']==tick and all(np.isfinite(v)for v in g['global_state'].values())and all(np.isfinite(v)for v in g['reference_state'].values()),'actual applied mesh chemistry tick/scalars')
        a=unpack(g['zone_state']);req(a.ndim==2 and a.shape[1]==3,'actual zone ATP/ADO/load shape');chem=g['global_state']
    req(all(np.isfinite(v)for v in r['global_after'].values()),'actual global post-state')
    columns=r['active_column_post_state'];req([c['zone']for c in columns]==active,'only actual active column state');physical_spikes=unpack(spike_receipt)
    zs=[]
    for c in columns:
        req(c['active_only']and np.isfinite(c['met_gain'])and set(c['state'])==set(FIELDS),'actual state fields')
        a={k:unpack(v)for k,v in c['state'].items()};req(all(x.shape==(1,256)for x in a.values()),'actual native cortical state dimensions')
        z={k:dict(mean=float(x.mean()),min=float(x.min()),max=float(x.max()))for k,x in a.items()}
        # Stored V_s/Theta difference is a descriptive post-reset quantity.
        z['stored_v_s_minus_theta']=dict(mean=float((a['v_s']-a['theta']).mean()),max=float((a['v_s']-a['theta']).max()))
        step=c.get('actual_step');ctl={}
        if step is not None:
            op={k:unpack(v)for k,v in step['outputs'].items()};inp={k:unpack(v)if v is not None else None for k,v in step['inputs'].items()};ctl=step['controls']
            req(all(x.shape==(1,256)for x in op.values())and np.array_equal(op['s'],physical_spikes[c['zone']]),'actual native step spike output / frame join')
            req(all(v is None or np.isfinite(v)for v in ctl.values()),'actual native step scalars')
            delta=op['v_s_pre_reset']-op['theta_eff']
            z['actual_pre_reset_v_minus_theta_eff']=dict(mean=float(delta.mean()),min=float(delta.min()),max=float(delta.max()),above=int(np.count_nonzero(delta>0)))
            for k,x in inp.items():
                if x is not None:z['actual_step_input_'+k]=dict(mean=float(x.mean()),min=float(x.min()),max=float(x.max()))
        zs.append(dict(zone=c['zone'],state=z,step_controls=ctl))
    aff=unpack(r['zone_afferents'])if r.get('zone_afferents')is not None else None
    if aff is not None:req(aff.ndim==3 and aff.shape[0]==4 and aff.shape[1]==1,'actual native zone-afferent tensor')
    aff_norms={str(i):float(np.linalg.norm(aff[i]))for i in active}if aff is not None else {}
    return dict(applied=chem,global_after=r['global_after'],zones=zs,active_zone_afferent_l2=aff_norms)

def summarize(rs):
    out=dict(frames=len(rs),active_zone_frames=sum(len(r['zones'])for r in rs),global_applied={},global_after={},zone_post_means={})
    for group,dest in(('applied','global_applied'),('global_after','global_after')):
        fs=collections.defaultdict(list)
        for r in rs:
            for k,v in r[group].items():fs[k].append(v)
        out[dest]={k:dict(n=len(v),median=float(np.median(v)),min=float(min(v)),max=float(max(v)))for k,v in fs.items()}
    fs=collections.defaultdict(list)
    for r in rs:
        for z in r['zones']:
            for k,v in z['state'].items():fs[k].append(v['mean'])
    aff=[v for r in rs for v in r['active_zone_afferent_l2'].values()];out['actual_active_zone_afferent_l2']=dict(n=len(aff),median=float(np.median(aff))if aff else None,min=float(min(aff))if aff else None,max=float(max(aff))if aff else None)
    ctl=collections.defaultdict(list)
    for r in rs:
        for z in r['zones']:
            for k,v in z['step_controls'].items():
                if v is not None:ctl[k].append(v)
    out['actual_step_controls']={k:dict(n=len(v),median=float(np.median(v)),min=float(min(v)),max=float(max(v)))for k,v in ctl.items()}
    out['zone_post_means']={k:dict(n=len(v),median=float(np.median(v)),min=float(min(v)),max=float(max(v)))for k,v in fs.items()}
    return out

def run(path):
    d=collections.defaultdict(list);train=collections.defaultdict(list);n=0;free=0;done=set();restored=set()
    op=gzip.open if str(path).endswith('.gz')else open
    with op(path,'rt')as f:
        for l in f:
            r=json.loads(l)
            if r['stage']=='arm_terminal'and r['status']=='COMPLETE':done.add((r['order'],r['mode']))
            elif r['stage']=='arm_restored':restored.add((r['order'],r['mode']))
            elif r['stage']=='hmce_train_physical'and r.get('physiology')is not None:
                x=receipt(r['physiology'],r['active'],r['tick'],r['spikes']);train[(r['order'],r['arm'],r['phase'])].append(x);n+=1
            elif r['stage']=='panel'and 'actual_free_physiology'in r:
                ph=[z for z in r['events']if z['stage']=='physical'];xs=r['actual_free_physiology'];req(len(ph)==len(xs),'actual free physical coverage')
                first=r['ranks'][0]['eventful']if r['ranks']else False
                for a,b in zip(ph,xs):
                    req(all(a[k]==b[k]for k in('tick','before','active','spikes','final')),'independent exact frame match')
                    x=receipt(b,a['active'],a['tick'],a['spikes']);free+=1
                    if r.get('arm')is None:continue
                    phase='PREP'if a['prep']else'ONSET'if a['position']==0 else'STOP_OR_CONTINUATION'
                    d[(r['order'],r['arm'],r['tag'],phase,'eventful'if first else'eventless')].append(x)
    arms=done&restored
    return dict(scope='actual chemistry frame input, actual NeuronOut pre-reset/effective threshold, step inputs, and post-tick active column state; statistical correlation only; no causal physiological parameter or energy inference',observed_train_frames=n,observed_free_frames=free,train={'/'.join(k):summarize(v)for k,v in train.items()if k[:2]in arms},free={'/'.join(k):summarize(v)for k,v in d.items()if k[:2]in arms})

def main():
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.input);a.out.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n');print({k:v for k,v in d.items()if k not in('train','free')})
if __name__=='__main__':main()
