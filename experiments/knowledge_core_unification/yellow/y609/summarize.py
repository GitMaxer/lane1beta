"""Aggregate exact independent actual Y609 panels without model or raw features."""
from pathlib import Path
import json,sys
SEEDS=(28641,28643,28647);PLANNED=8
NAMES=('event','gibbs','markov','original','minimum_mass','adaptive','frozen_g')
def summarize(root):
 out=[]
 for seed in SEEDS:
    a=json.loads((root/f'{seed}.audit.json').read_text())
    assert a['seed']==seed and a['planned']==PLANNED and len(a['panels'])<=PLANNED
    panels=[];costs=[];differ=0;counts={k:dict(attempted=PLANNED,route_covered=0,qualified=0) for k in NAMES}
    for p in a['panels']:
        if p['admission']!='current_panel':panels.append(dict(admission=p['admission'],raw_sha=p['raw_sha'],history_ticks=p['history_ticks']));continue
        row=dict(history_ticks=p['history_ticks'],raw_sha=p['raw_sha'],history_sha=p['history_sha'],theta_sha=p['theta_sha'],admission=p['admission'],actual_nominal=len(p['arms']),actual_active=len(p['actual_route']),actual_qualified=sum(v['status']=='qualified_actual' for v in p['arms'].values()),policies={})
        for k in NAMES:
            v=p['policies'][k];counts[k]['route_covered']+=int(v['route_covered']);counts[k]['qualified']+=int(v['qualified_actual']);r=dict(zone=v['zone'],route_covered=v['route_covered'],qualified_actual=v['qualified_actual'])
            if v['qualified_actual']:
                arm=p['arms'][str(v['zone'])];r.update(observed=arm['observed'],tonic_units=arm['tonic_units'],mass_units=arm['nominal_mass_units'])
            row['policies'][k]=r
        x=row['policies']['adaptive'];y=row['policies']['frozen_g'];differ+=int(x['zone']!=y['zone'])
        if x['qualified_actual'] and y['qualified_actual']:costs.append(dict(adaptive_tonic=x['tonic_units'],frozen_tonic=y['tonic_units'],adaptive_mass=x['mass_units'],frozen_mass=y['mass_units']))
        panels.append(row)
    result=dict(seed=seed,raw_sha=a['raw_sha'],history_ticks=a['history_ticks'],committed=a['committed'],speculative=a['speculative'],planned=PLANNED,audited=len(a['panels']),policies=counts,different_nomination=differ,dual_success_pairs=len(costs),dual_success_costs={k:sum(r[k] for r in costs) for k in ('adaptive_tonic','frozen_tonic','adaptive_mass','frozen_mass')},theta_sha=a['theta_sha'],panels=panels)
    result['adaptive_gain']=counts['adaptive']['qualified']-counts['frozen_g']['qualified'];out.append(result)
 pooled={k:dict(attempted=sum(r['policies'][k]['attempted'] for r in out),qualified=sum(r['policies'][k]['qualified'] for r in out),route_covered=sum(r['policies'][k]['route_covered'] for r in out)) for k in NAMES}
 positive=sum(r['adaptive_gain']>0 for r in out);regress=sum(r['adaptive_gain']<0 for r in out)
 return dict(owners=out,pooled=pooled,adaptive_gain_owners=positive,adaptive_regression_owners=regress,different_nomination=sum(r['different_nomination'] for r in out),strict_gate=positive>=2 and regress==0 and all(r['audited']==PLANNED for r in out),committed=sum(r['committed'] for r in out),speculative=sum(r['speculative'] for r in out),physical_authority=False,production_activation=False)
if __name__=='__main__':
 d=summarize(Path(sys.argv[1]));Path(sys.argv[2]).write_text(json.dumps(d,indent=2)+'\n');print({k:v for k,v in d.items() if k!='owners'})
