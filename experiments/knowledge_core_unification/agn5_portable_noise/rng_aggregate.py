"""Causal device RNG ablation aggregation. Explicit native/CPU/common and
PV tie modes, count only completed actual receipts. No raw event arrays.
"""
from __future__ import annotations
import argparse,json,collections,importlib.util
from pathlib import Path
p=Path(__file__).with_name('aggregate_followup.py');spec=importlib.util.spec_from_file_location('agn5b_aggregate',p);b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)

def rng_summary(xs):
 groups=collections.defaultdict(dict)
 for x in xs:
    k=(x['seed'],x['columns'],x['neurons'],x['mode']);
    if x['device'] in groups[k]:raise ValueError('duplicate device RNG receipt')
    groups[k][x['device']]=x
 out=[]
 for k,d in sorted(groups.items()):
    row=dict(seed=k[0],shape=list(k[1:3]),mode=k[3],devices=sorted(d),actual_ticks=sum(x['actual_ticks'] for x in d.values()))
    if len(d)==2:
        a,c=d['cpu'],d['cuda'];rs=list(zip(a['rows'],c['rows'],strict=True));exact={v:sum(x[v]==y[v] for x,y in rs) for v in ('cue_sha','spike_sha','spike_count','mesh_sha','final_sha','active_experts')};zone=[]
        for x,y in rs:
            aa={r['zone']:r for r in x['background_and_pv']};bb={r['zone']:r for r in y['background_and_pv']};zone.extend((aa[i],bb[i]) for i in sorted(set(aa)&set(bb)))
        row.update(assigned=len(rs),same_source_and_weights=all(a[v]==c[v] for v in ('source_sha','cue_sha','weight_sha','mesh_weight_sha')),exact=exact,first_spike_difference=next((i+1 for i,(x,y) in enumerate(rs) if x['spike_sha']!=y['spike_sha']),None),common_zone_slots=len(zone),background_exact=sum(x['background_sha']==y['background_sha'] for x,y in zone),pv_targets_exact=sum(x['pv_sha']==y['pv_sha'] for x,y in zone),background_count_equal=sum(x['background_count']==y['background_count'] for x,y in zone),max_rate_sum_difference=max((abs(x['rate_sum']-y['rate_sum']) for x,y in zone),default=0))
    out.append(row)
 return out

def aggregate(paths):
 rng=[];other=[];files=[];components=[];ticks=collections.Counter()
 for p in sorted(paths,key=lambda v:v.name):
    if 'portable_rng_bench_' in p.name:
        x=b.a.read(p)
        if x['actual_ticks']!=0:raise ValueError('detached arithmetic count')
        components.append(dict(file=p.name,**x))
    elif 'device_random_control_' in p.name:
        x=b.a.read(p);rng.append(x);ticks[x['device']]+=x['actual_ticks'];files.append(dict(file=p.name,seed=x['seed'],device=x['device'],mode=x['mode'],ticks=x['actual_ticks']))
    else:other.append(p)
 q=b.aggregate(other);ticks.update(q['ticks_by_device']);return dict(complete_receipts=len(paths),total_actual_ticks=sum(ticks.values()),ticks_by_device=dict(ticks),rng_receipts=files,rng_pairs=rng_summary(rng),detached_components=components,other=q)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(aggregate(a.paths),sort_keys=True,allow_nan=False,indent=2)+'\n')
