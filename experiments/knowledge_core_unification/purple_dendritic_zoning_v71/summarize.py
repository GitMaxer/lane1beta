"""Compact matched-layout audit and source-only component effect summary."""
import argparse,gzip,json,statistics
from pathlib import Path
FACTORS=('role','reverse','attribute','context')
LAYOUTS=('stock_raw','stock_typed','typed','deranged')
def need(ok,msg):
    if not ok:raise ValueError(msg)
def summarize(a):
    s=a['seeds'];rr={(v['seed'],v['layout'],v['apical'],v['gain']):v for v in a['runs']}
    need(len(rr)==216 and a['D']==64 and a['K']==7,'complete fixed component grid')
    def avg(layout,gate,gain,t,stage,f,metric):
        return statistics.mean(rr[i,layout,gate,gain]['snapshots'][str(t)]['stages'][stage][f][metric]for i in s)
    for i in s:
        for gate in ('neutral','source_context','common_sham'):
            for gain in a['gains']:
                x=[rr[i,m,gate,gain]for m in ('stock_typed','typed','deranged')]
                need(len({r['input_sha']for r in x})==1 and len({r['apical_sha']for r in x})==1,'same actual supplied component stimulus and gate across layouts')
                need(len({tuple(r['fan_in'])for r in x})==1,'same fan-in')
                need(all(abs(v-w)<1e-6 for r in x for v,w in zip(r['branch_weight_norm'],x[0]['branch_weight_norm'])),'same branch weight norm')
    primary={}
    for stage in ('prebranch','cascade','branch_v_dynamic','branch_drive','plateau_duration','somatic_conductance'):
        primary[stage]={}
        for f in FACTORS:
            d={}
            for m in LAYOUTS:
                d[m]={'mean_distance':avg(m,'neutral',1.,32,stage,f,'mean_relative_distance')}
                if stage!='somatic_conductance':
                    d[m]['intended_branch_fraction']=avg(m,'neutral',1.,32,stage,f,'intended_branch_fraction')
            primary[stage][f]=d
    cells=[]
    for gain in a['gains']:
        for t in a['ticks']:
            for f in FACTORS:
                d=[rr[i,'typed','neutral',gain]['snapshots'][str(t)]['stages']['somatic_conductance'][f]['mean_relative_distance']-rr[i,'stock_typed','neutral',gain]['snapshots'][str(t)]['stages']['somatic_conductance'][f]['mean_relative_distance']for i in s]
                u=[rr[i,'typed','source_context',gain]['snapshots'][str(t)]['stages']['somatic_conductance'][f]['mean_relative_distance']-rr[i,'typed','common_sham',gain]['snapshots'][str(t)]['stages']['somatic_conductance'][f]['mean_relative_distance']for i in s]
                cells.append(dict(gain=gain,tick=t,factor=f,typed_minus_stock_typed_mean=statistics.mean(d),typed_higher_seeds=sum(x>0 for x in d),source_context_minus_common_sham_mean=statistics.mean(u),source_context_higher_seeds=sum(x>0 for x in u)))
    return dict(scope=a['scope'],matched_controls_verified=True,trajectory_count=len(rr),native_batch_step_calls=len(rr)*max(a['ticks']),physical_component_source_steps=len(rr)*max(a['ticks'])*a['actual_source_cases'],primary_neutral_gain1_tick32=primary,paired_soma_effect=cells)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('results',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    with gzip.open(a.results,'rt')if a.results.suffix=='.gz'else a.results.open()as f:r=summarize(json.load(f))
    a.out.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
