"""AGN-2 native actual integrated Flat research operating-point contrast.
Uses unmodified AGN1 adapter and HMT14 fixture, c_m=.1 vs standard c_m=1.;
source and same-state native read-only paths; no thresholds/forced spikes.
"""
from __future__ import annotations
import argparse,json,math,random,tempfile,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from blue_contact_native.upstream.native_audit import _new_owner,Source,_actual_tick,_checkpoint,_native_sha,FIT,HELD,CONTACT_BUDGET,DOSE_FRACTION
from blue_contact_native.upstream.native_adapter import BranchAdapter,digest
from agn2_native.phys_trace import observe_actual

MODES=('stock','disabled','flat','typed')
TICKS=3
SWAPS=((0,1),(2,3),(4,5))

def owner(seed,root,cm):
    q=_new_owner(seed,root)
    if cm not in (.1,1.):raise ValueError('only published research/native default capacitance')
    for c in q.moe_cortex.columns:c.pyr.cfg.c_m=cm
    return q

def stats(x):
    a=np.asarray(x,np.float64).ravel()
    return dict(n=int(a.size),min=float(a.min()),mean=float(a.mean()),max=float(a.max())) if a.size else dict(n=0,min=None,mean=None,max=None)

def flatten(diag,rows):
    out={};tickset={r['tick'] for r in rows}
    for r in rows:
        t=r['tick'];actual={int(z):b for b in r['branches'] for z in [b['zone']]}
        for z,b in actual.items():
            d=diag[(t,z)]
            if not np.array_equal(d['emitted'],np.asarray(b['soma_spikes'],dtype=d['emitted'].dtype)):raise RuntimeError('actual native emission differs from zone receipt')
            if not np.array_equal(d['branch_activity'],np.asarray(b['branch_activity'],dtype=d['branch_activity'].dtype)):raise RuntimeError('actual branch state differs from AGN adapter receipt')
            d.update(dose=float(b['delivered_norm']),source=r['sensory_sha'],geometry=r['geometry_sha'],role='native_declared_HMT',contact_count=int(b['delivered_contacts']))
            out[(t,z)]=d
    if set(out)!=set(diag) or set(t for t,z in out)!=tickset:raise RuntimeError('trace coverage')
    return out

def summarize(rows,diag):
    q=Counter(); values={k:[] for k in ('raw_branch','g_tree','g_ampa','g_rec','g_nmda','basal','margin','theta','energy','vd','va','branch_voltage')};neg=[];pos=[]
    for d in diag.values():
        q['slots']+=1;q['cells']+=d['margin'].size;q['branch_slots']+=d['branch_activity'].size;q['active_branch']+=int(np.count_nonzero(d['branch_activity']));q['plateau']+=int(d['plateau'].sum());q['centered']+=d['centered'];q['refractory']+=int((d['refr']>0).sum());q['down']+=int(d['down'].sum());q['supra']+=int(d['supra'].sum());q['emitted']+=int(np.count_nonzero(d['emitted']));q['supra_refractory']+=int((d['supra']&(d['refr']>0)).sum());q['supra_down']+=int((d['supra']&d['down']).sum());q['dose_positive_slots']+=d['dose']>0;q['contacts']+=d['contact_count'];q['g_tree_gt7_5']+=int((d['g_tree']>7.5).sum());q['g_tree_near8']+=int((d['g_tree']>=7.99).sum());
        opened=(d['refr']<=0)&~d['down'];m=d['margin'];neg.extend(-m[opened&(m<=0)]);pos.extend(m[opened&(m>0)])
        for k in values:values[k].extend(d[k].ravel())
    return dict(counts=dict(q),ranges={k:stats(v) for k,v in values.items()},negative_headroom=stats(neg),positive_headroom=stats(pos),dose=stats([x['dose'] for x in diag.values()]),
        atp_drop_sum=float(sum(np.mean(r['chemistry_before_atp'])-np.mean(r['chemistry_after_atp']) for r in rows)),ado_rise_sum=float(sum(np.mean(r['chemistry_after_ado'])-np.mean(r['chemistry_before_ado']) for r in rows)),spikes=sum(r['spike_count'] for r in rows),clock_ticks=sum(r['physical_ticks'] for r in rows),physical_ms=float(sum(r['physical_ns'] for r in rows)/1e6))

def compare(a,b):
    q=Counter();maximum=Counter();rows=[];aa,bb=a['diag'],b['diag'];keys=sorted(set(aa)&set(bb));q['assigned_slots']=len(set(aa)|set(bb));q['common_slots']=len(keys);q['unmatched_slots']=len(set(aa)^set(bb));
    for k in keys:
        x,y=aa[k],bb[k];error=abs(x['dose']-y['dose']);rel=error/max(x['dose'],y['dose'],1e-30);matched=x['dose']>0 and y['dose']>0 and error<=2e-6 and rel<=1e-5;q['positive_matched']+=matched;q['positive_pairs']+=x['dose']>0 and y['dose']>0;maximum['dose_abs_error']=max(maximum['dose_abs_error'],error);maximum['dose_rel_error']=max(maximum['dose_rel_error'],rel)
        z=dict(tick=k[0],zone=k[1],dose_a=x['dose'],dose_b=y['dose'],positive_matched=matched)
        for name in ('raw_branch','g_tree','g_ampa','g_rec','g_nmda','basal','margin','theta','energy','vd','va','branch_voltage'):
            delta=x[name].astype(np.float64)-y[name].astype(np.float64);v=float(abs(delta).max());z[name+'_max_delta']=v;maximum[name+'_max_delta']=max(maximum[name+'_max_delta'],v);q[name+'_changed']+=v>0
        for name in ('supra','emitted','refr','down','plateau'):
            v=int(np.count_nonzero(x[name]!=y[name]));z[name+'_changed']=v;q[name+'_changed']+=v
            if matched:q['matched_'+name+'_changed']+=v
        m=y['margin'];opened=(y['refr']<=0)&~y['down'];d=x['margin']-m;negative=opened&(m<=0);up=negative&(d>0);q['open_negative']+=int(negative.sum());q['toward_threshold']+=int(up.sum());q['toward_insufficient']+=int((up&(d<=-m)).sum());q['crossed_up']+=int((up&(x['margin']>0)).sum());q['matched_crossed_up']+=int((up&(x['margin']>0)).sum()) if matched else 0
        rows.append(z)
    q['route_equal_steps']=sum(x['active_experts']==y['active_experts'] for x,y in zip(a['rows'],b['rows'],strict=True));q['assigned_steps']=len(a['rows'])
    q['whole_spike_changed']=sum(int(np.count_nonzero(np.asarray(x['spikes'])!=np.asarray(y['spikes']))) for x,y in zip(a['rows'],b['rows'],strict=True))
    return dict(counts=dict(q),maximum=dict(maximum),slots=rows)

def run(seed,root,cm,event_budget=None):
    q=owner(seed,root,cm);src=Source(q,seed,event_budget);anchor=_checkpoint(q);w=_native_sha(q);cases=[];ticks=0
    try:
        for i,k in enumerate(HELD):
            arms={}
            for mode in MODES:
                a=None if mode=='stock' else BranchAdapter(q,mode=mode,seed=seed+2000,contact_budget=CONTACT_BUDGET,fraction=DOSE_FRACTION)
                with q.evaluation_context(strict_content=True):
                    # Observe stock and disabled through exactly the same trace;
                    # the original AGN adapter's disabled class scope does no add.
                    with observe_actual(q) as diag:rows=[_actual_tick(q,src,k,mode,a,learn=False) for _ in range(TICKS)]
                ticks+=TICKS
                if _checkpoint(q)!=anchor or _native_sha(q)!=w:raise RuntimeError('native read-only rollback')
                arms[mode]=dict(rows=rows,diag=flatten(diag,rows))
            parity=compare(arms['stock'],arms['disabled']);p=parity['counts'];mx=parity['maximum'];
            if p['whole_spike_changed'] or p['unmatched_slots'] or p['route_equal_steps']!=TICKS or any(v for k,v in mx.items()) or any(p.get(n+'_changed',0) for n in ('supra','emitted','refr','down','plateau')):raise RuntimeError('stock/disabled parity')
            for a,b in zip(arms['stock']['rows'],arms['disabled']['rows'],strict=True):
                for name in ('chemistry_before_atp','chemistry_after_atp','chemistry_before_ado','chemistry_after_ado','observed_load'):
                    if a[name]!=b[name]:raise RuntimeError('stock/disabled chemistry parity')
            comparisons={x+' vs '+y:compare(arms[x],arms[y]) for x,y in [('typed','flat'),('typed','stock'),('flat','stock')]}
            first=[r for r in comparisons['typed vs flat']['slots'] if r['tick']==arms['typed']['rows'][0]['tick']];
            if not first or any(not r['positive_matched'] for r in first):raise RuntimeError('first actual paired matched dose missing')
            cases.append(dict(index=i,key=list(k),stock_disabled_exact=True,pair_first_matched=len(first),arms={m:summarize(a['rows'],a['diag']) for m,a in arms.items()},comparisons=comparisons,_raw=arms))
        pairs=[]
        for i,j in SWAPS:
            a,b=cases[i]['_raw'],cases[j]['_raw'];row={}
            for m in MODES:
                r=compare(a[m],b[m]);r['same_sensory']=a[m]['rows'][0]['sensory_sha']==b[m]['rows'][0]['sensory_sha'];row[m]=r
            pairs.append(dict(pair=[i,j],arms=row))
        for c in cases:del c['_raw']
        return dict(seed=seed,c_m=cm,shape=[2,32],event_budget=event_budget,actual_ticks=ticks,case_ticks=TICKS,source_hmt_sha=src.table_sha,native_weight_sha=w,stock_disabled_exact=sum(c['stock_disabled_exact'] for c in cases),cases=cases,role_pairs=pairs,scope='actual integrated Flat, native AGN1 adapter, no HKB/SLL/learning, no threshold/forced spikes')
    finally:q.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--cm',type=float,required=True);p.add_argument('--event-budget',type=int,default=None);p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:
    root=Path(t);(root/'vocab.json').write_text(json.dumps({chr(97+i):i for i in range(9)}));(root/'merges.txt').write_text('#version: 0.2\n');r=run(a.seed,root,a.cm,a.event_budget);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
