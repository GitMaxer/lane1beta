"""Independent receipt-level aggregate for AGN-4 experiments (no raw state)."""
from __future__ import annotations
import argparse,json,lzma
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

def load(p):return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())

def partition(campaign,kind,cohort=None):
    cs=[c for ph in campaign['phases'] for i,c in enumerate(ph['cases']) if cohort is None or (i<8)==(cohort=='cal')];arms=tuple(cs[0]['arms']);phases=campaign['phases'];out={};control={};bounds=Counter();ret=[]
    for m in arms:
        rows=[c['arms'][m] for c in cs];events=[];pairs=0;slots=0;eq=0;bits=0;neutral_bits=0
        for ph in phases:
          for p in ph['role_pairs']:
            if cohort is not None and p['cohort']!=cohort:continue
            pairs+=1;r=p['arms'][m];c=r['counts'];i,j=p['pair'];a,b=[ph['cases'][k]['arms'][m]['spike_count'] for k in (i,j)]
            if not r['same_sensory'] or not r['same_route']:raise ValueError('role source/route changed')
            z=c['whole_spike_changed'];slots+=c['positive_matched'];bits+=z;neutral_bits+=z-abs(a-b)
            if z:
                eq+=a==b;events.append(dict(phase=ph['prefix_ticks'],pair=p['pair'],bits=z,counts=[a,b]))
        num=[r['min_open_abs_margin'] for r in rows if r['min_open_abs_margin'] is not None]
        v=dict(cases=len(rows),role_pairs=pairs,role_diff=len(events),equal_count_pairs=eq,bits=bits,neutral_bits=neutral_bits,matched_role_slots=slots,spikes=sum(r['spike_count'] for r in rows),open=sum(r['counts'].get('open',0) for r in rows),negative=sum(r['counts'].get('negative',0) for r in rows),plateaux=sum(r['counts'].get('plateaux',0) for r in rows),mean_load=float(np.mean([r['load'] for r in rows])),mean_g_tree=float(np.mean([r['mean_g_tree'] for r in rows])),mean_energy=float(np.mean([r['mean_energy'] for r in rows])),min_open_margin=min(num) if num else None,events=events)
        if 'predict_error' in rows[0]:v['max_predict_error']=max(r['predict_error'] for r in rows);v['predict_cells']=sum(r.get('predict_cells',0) for r in rows)
        for k in ('local_predict_ns','local_rotation_ns','local_predict_compute_ns'):
            if k in rows[0]:v['median_'+k]=float(np.median([r[k] for r in rows]))
        out[m]=v
    for name in cs[0]['comparisons']:
      cc=Counter();mx={};errors=Counter();admissions=Counter();matched_angles=0;conserved=0;pred_actual_match=0;count_preserved=0
      for case in cs:
        a=case['comparisons'][name];r=a['comparison'] if 'comparison' in a else a;c=r['counts']
        if not r['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise ValueError('actual paired contact dose')
        cc.update(c)
        for k,v in r['maximum'].items():mx[k]=max(mx.get(k,0),v)
        for z in a.get('conservation',case.get('conservation',{}).get(name,[])):
            conserved+=1;admissions[z.get('admission','admitted' if z['angle']>0 else 'abstain')]+=1
            matched_angles+=z['angle']==z.get('fixed_angle',z['angle'])
            for k,v in z.items():
                if 'error' in k and isinstance(v,(int,float)):errors[k]=max(errors[k],v)
            if 'predicted_counts' in z:
                pred_actual_match+=z['predicted_counts']==z['actual_counts'];count_preserved+=z['actual_counts'][0]==z['actual_counts'][1]==z['actual_counts'][2]
      control[name]=dict(counts=dict(cc),maximum=mx,conserved_slots=conserved,matched_angles=matched_angles,admissions=dict(admissions),max_errors=dict(errors),pred_actual_match=pred_actual_match,count_preserved=count_preserved)
    if kind=='reach':
        for ph in phases:
          for p in ph['role_pairs']:
            bounds['pairs']+=1;bounds['possible']+=p['possible_count_neutral_upper_bound'];bounds['zero_cells']+=p['unique_reachable_cells']==0;bounds['one_cell']+=p['unique_reachable_cells']==1;bounds['two_plus_cells']+=p['unique_reachable_cells']>=2;bounds['actual_equal_aligned']+=p['actual_equal_count']['aligned'];bounds['actual_equal_sham']+=p['actual_equal_count']['sham']
        for c in cs:
            for b in c['bounds']:bounds['open_cells']+=b['open'];bounds['up_cells']+=b['up'];bounds['down_cells']+=b['down']
    if kind=='plastic':
        for c in cs:
            if c['retention'] is not None:ret.append(c['retention']['counts']['whole_spike_changed'])
    return dict(arms=out,controls=control,bounds=dict(bounds),retention_cases=len(ret),retention_exact=sum(x==0 for x in ret),retention_changed_bits=sum(ret))

def validate_ticks(c):
    n=sum(len(p['cases'])*len(p['cases'][0]['arms']) for p in c['phases'])
    if c['actual_ticks']!=n+c['history_ticks']:raise ValueError('physical budget mismatch')

def aggregate(paths):
    groups=defaultdict(list);total=0;panel=[]
    for p in sorted(paths):
        d=load(p);kind=p.name.split('_')[0];total+=d['actual_ticks'];base=dict(seed=d['seed'],kind=kind,ticks=d['actual_ticks'],source_sha=d['source_sha']);subs=[]
        if kind in ('learned','plastic'):
            n=sum(c['actual_ticks'] for c in d['campaigns'])+(d['collection']['ticks'] if kind=='plastic' else 0)
            if n!=d['actual_ticks']:raise ValueError('total campaign ticks')
            for c in d['campaigns']:
                validate_ticks(c);key=kind+'_'+c['cohort'];z=partition(c,kind);groups[key].append(dict(seed=d['seed'],**z));subs.append(dict(cohort=c['cohort'],actual_ticks=c['actual_ticks'],history_ticks=c['history_ticks'],**z))
            if kind=='learned':base.update(fitted=d['fitted'],gated=d['gated'],fit_report=d['fit_report'],cal_report=d['cal_report'])
            else:base.update(collection=d['collection'],learning=[dict(zone=z['zone'],A={k:v for k,v in z['A'].items() if k!='history'},B={k:v for k,v in z['B'].items() if k!='history'},B_unprotected={k:v for k,v in z['B_unprotected'].items() if k!='history'},map_B_digest=z['map_B_digest'],permuted_digest=z['permuted_digest'],permuted_norm=z['permuted_norm']) for z in d['learning']])
        elif kind=='expanded':
            validate_ticks(d)
            for cohort in ('cal','held'):
                z=partition(d,kind,cohort);groups[kind+'_'+cohort].append(dict(seed=d['seed'],**z));subs.append(dict(cohort=cohort,**z))
        else:
            validate_ticks(d);z=partition(d,kind);key=kind
            if kind in ('scale','reach','ladder','global'):key+=f"_{d['columns']}x{d['neurons']}";base.update(columns=d['columns'],neurons=d['neurons']);
            if kind=='scale':key+=('_noise' if d['stochastic'] else '_no_noise');base['stochastic']=d['stochastic']
            groups[key].append(dict(seed=d['seed'],**z));subs.append(dict(cohort=key,**z))
        panel.append(dict(**base,campaigns=subs))
    summary={}
    for key,rs in groups.items():
        a={};controls={};bounds=Counter();
        for m in rs[0]['arms']:
            vals=[x['arms'][m] for x in rs];s=Counter()
            for v in vals:s.update({k:v[k] for k in ('cases','role_pairs','role_diff','equal_count_pairs','bits','neutral_bits','matched_role_slots','spikes','open','negative','plateaux')})
            a[m]=dict(s);a[m]['positive_seeds']=sum(v['role_diff']>0 for v in vals);a[m]['equal_count_seeds']=sum(v['equal_count_pairs']>0 for v in vals)
            for k in ('mean_load','mean_g_tree','mean_energy'):a[m][k]=sum(v[k]*v['cases'] for v in vals)/s['cases']
            if 'max_predict_error' in vals[0]:a[m]['max_predict_error']=max(v['max_predict_error'] for v in vals);a[m]['predict_cells']=sum(v['predict_cells'] for v in vals)
            for k in ('median_local_predict_ns','median_local_rotation_ns','median_local_predict_compute_ns'):
                if k in vals[0]:a[m][k]=float(np.median([v[k] for v in vals]))
            a[m]['events']=[dict(seed=x['seed'],**e) for x in rs for e in x['arms'][m]['events']]
        for m in rs[0]['controls']:
            co=Counter();mx={};er={};ad=Counter();c=Counter()
            for x in rs:
                v=x['controls'][m];co.update(v['counts']);ad.update(v['admissions']);c.update({k:v[k] for k in ('conserved_slots','matched_angles','pred_actual_match','count_preserved')})
                for k,z in v['max_errors'].items():er[k]=max(er.get(k,0),z)
                for k,z in v['maximum'].items():mx[k]=max(mx.get(k,0),z)
            controls[m]=dict(counts=dict(co),maximum=mx,admissions=dict(ad),max_errors=er,**c)
        for x in rs:bounds.update(x['bounds'])
        summary[key]=dict(seeds=[x['seed'] for x in rs],arms=a,controls=controls,bounds=dict(bounds),retention_cases=sum(x['retention_cases'] for x in rs),retention_exact=sum(x['retention_exact'] for x in rs),retention_changed_bits=sum(x['retention_changed_bits'] for x in rs))
    return dict(actual_ticks=total,panels=panel,groups=summary)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(aggregate(a.paths),indent=2,allow_nan=False))
