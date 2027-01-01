"""Independent second checkpoint aggregate. Actual physical ticks counted once;
probe arithmetic and detached native MESH component replay counted separately.
No raw state needed. Core receipt aggregation remains unchanged.
"""
from __future__ import annotations
import argparse,json,lzma
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
# Resolve the published sibling explicitly: AGN-3 also has an aggregate.py.
# This avoids silently choosing the older module via PYTHONPATH order.
from importlib.util import spec_from_file_location,module_from_spec
_core_path=Path(__file__).resolve().parent.parent/'agn4_local_causal'/'aggregate.py'
if _core_path.is_file():
    _spec=spec_from_file_location('agn4_core_receipt_aggregate',_core_path)
    if _spec is None or _spec.loader is None:raise ImportError('AGN-4A receipt aggregator unavailable')
    _core=module_from_spec(_spec);_spec.loader.exec_module(_core)
    core_aggregate,partition=_core.aggregate,_core.partition
else:
    # Standalone local reproduction: AGN-4A first on PYTHONPATH.
    from aggregate import aggregate as core_aggregate,partition

def load(p):return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())
def pair_out(phase,pair,m):
    z=pair['arms'][m]['counts']['whole_spike_changed'];i,j=pair['pair'];a,b=[phase['cases'][v]['arms'][m]['spike_count'] for v in (i,j)]
    return z>0,z>0 and a==b,z

def active(panels):
    per={};total=0;rows=[]
    for d in panels:
      steps=d['cal_probes']['actual_ticks']+d['held_probes']['actual_ticks']+sum(x['actual_ticks'] for x in d['campaigns'])
      if steps!=d['actual_ticks']:raise ValueError('active physical ticks')
      total+=steps;rows.append(dict(seed=d['seed'],prior_policy=d['previous_fitted'],gates=d['gates'],actual_ticks=steps))
      for typ in ('cal','held'):
        c=d['campaigns'][0 if typ=='cal' else 1];probe=d[typ+'_probes'];sels=d[typ+'_selection'];alias=d['aliases'];g=per.setdefault(typ,{})
        if len(set(len(x) for x in sels.values()))!=1:raise ValueError('selector budget mismatch')
        for method,ph in sels.items():
          z=g.setdefault(method,{'probe':Counter(),'arms':defaultdict(Counter)})
          p=[x for x in probe['rows'] if x['phase'] in ph];z['probe'].update(reach=sum(x['reachable'] for x in p),opponent=sum(x['opponent_possible'] for x in p),phases=len(p))
          for m in ['fixed','fitted']+(['analytic','gated_'+method] if typ=='held' else []):
            real=alias.get(m,m);sh=alias.get(m+'_sham',m+'_sham');name='gated' if m.startswith('gated') else m;acc=z['arms'][name]
            for r in c['phases']:
              if r['prefix_ticks'] not in ph:continue
              for pair in r['role_pairs']:
                x,y,b=pair_out(r,pair,real);s,_,_=pair_out(r,pair,sh);acc.update(pairs=1,events=x,equal=y,bits=b,sham=s)
    return dict(actual_ticks=total,panels=rows,selectors=per)

def history(panels):
    groups={};total=0
    for d in panels:
      ticks=0
      for r in d['panels']:
        h=r['history'];n=r['n'];
        if h['ticks']!=2*n or h['stimuli']!=n or h['idles']!=n:raise ValueError('matched sensory history')
        ticks+=h['ticks']+len(r['cases'])*len(r['cases'][0]['arms']);key=f"{d['columns']}x{d['neurons']}_{n}_{r['schedule']}";g=groups.setdefault(key,dict(n=0,history=Counter(),arms=defaultdict(Counter),reach=0))
        g['n']+=1;g['history'].update({k:h[k] for k in ('ticks','stimuli','idles','sensory_squared_dose','total_spikes','mean_normalized_load','atp_mean','ado_mean')});g['reach']+=sum(p['unique_reachable_cells']>=2 for p in r['role_pairs'])
        for p in r['role_pairs']:
            for m in p['arms']:
                a,b,c=pair_out(r,p,m);g['arms'][m].update(pairs=1,events=a,equal=b,bits=c)
      if ticks!=d['actual_ticks']:raise ValueError('history physical ticks')
      total+=ticks
    return dict(actual_ticks=total,groups=groups)

def trajectories(panels):
    total=0;selected=[]
    for d in panels:
        n=len(d['continuation_cues'])+1
        if d['actual_ticks']!=d['history_ticks']+8*n*len(d['rows']):raise ValueError('trajectory physical ticks')
        total+=d['actual_ticks'];selected.extend((d,v) for v in d['rows'] if v['full_equal_count_initial_swap'])
    rows=[]
    for i in range(len(panels[0]['continuation_cues'])+1):
        role=[v['actual_role'][i] for _,v in selected];typed=[v['typed'][i] for _,v in selected];sham=[v['sham'][i] for _,v in selected];cross=[(v['replay_A_to_B'][i],v['replay_B_to_A'][i]) for _,v in selected];rows.append(dict(offset=i,spike_diff=sum(a['spike_hamming']>0 for a in role),mesh_diff=sum(not a['mesh_exact'] for a in role),mesh_norm_median=float(np.median([a['normalized_l2'] for a in role])),mesh_norm_max=max(a['normalized_l2'] for a in role),typed_max=max(a['normalized_l2'] for a in typed),sham_max=max(a['normalized_l2'] for a in sham),both_cross_exact=sum(a['mesh_exact'] and b['mesh_exact'] for a,b in cross),both_cross_closer=sum(a['normalized_l2']<x['normalized_l2'] and b['normalized_l2']<x['normalized_l2'] for (a,b),x in zip(cross,role))))
    return dict(actual_ticks=total,selected_equal_count_pairs=len(selected),seeds=len({d['seed'] for d,_ in selected}),offsets=rows),{(d['seed'],tuple(v['pair'])) for d,v in selected}

def mediation(panels,selected):
    total=0;comp=0;rows=[]
    for d in panels:
        n=len(d['rows'][0]['trajectory']);
        if d['actual_ticks']!=d['history_ticks']+2*n*len(d['rows']) or d['component_steps']!=3*n*len(d['rows']):raise ValueError('mediation physical/component counts')
        total+=d['actual_ticks'];comp+=d['component_steps'];rows.extend((d,r) for r in d['rows'] if (d['seed'],tuple(r['pair'])) in selected)
    offsets=[]
    for i in range(len(rows[0][1]['trajectory'])):
        z=[r['trajectory'][i] for _,r in rows];actual=[x['actual_normalized'] for x in z];cf=[x['equalized_recurrence_normalized'] for x in z];offsets.append(dict(offset=i,actual_median=float(np.median(actual)),equalized_median=float(np.median(cf)),actual_max=max(actual),equalized_max=max(cf),exact_after_equalizing=sum(x['exact_after_equalization'] for x in z),reduced=sum(a>b for a,b in zip(actual,cf))))
    return dict(actual_ticks=total,component_steps=comp,selected_pairs=len(rows),offsets=offsets)

def forecasts(probes,evals):
    total=sum(p['actual_ticks'] for p in probes);g={};probe_ticks=sum(p['probe_ticks'] for p in probes)
    for d in evals:
      c=d['campaign'];total+=d['actual_ticks'];
      if d['actual_ticks']!=c['actual_ticks']:raise ValueError('forecast held tick count')
      for m,ph in d['selections'].items():
        a=g.setdefault(m,dict(probe=Counter(),arms=defaultdict(Counter)));a['probe'].update(d['probe_qualification'][m]);
        for r in c['phases']:
          if r['prefix_ticks'] not in ph:continue
          for p in r['role_pairs']:
            for arm in ('fixed','analytic'):
              x,y,z=pair_out(r,p,arm);s,_,_=pair_out(r,p,arm+'_sham');a['arms'][arm].update(pairs=1,events=x,equal=y,sham=s)
    return dict(actual_ticks=total,diagnostic_probe_ticks=probe_ticks,train_probes=sum(p.get('neurons',32)==32 for p in probes)-len(evals),test_owners=len(evals),scale_probe_owners=sum(p.get('neurons',32)!=32 for p in probes),hypothetical_saved_held_probe_ticks=sum(d['hypothetical_saved_probe_ticks'] for d in evals),selectors=g)

def atlas(panels):
    groups={};total=0
    for d in panels:
      # six permutations × 6 identity triples × five arms per phase
      n=sum(len(r['groups'])*6*len(r['groups'][0]['arms']) for r in d['phases']);
      if d['actual_ticks']!=d['history_ticks']+n:raise ValueError('atlas physical ticks')
      total+=d['actual_ticks'];key=f"{d['columns']}x{d['neurons']}"
      g=groups.setdefault(key,{'cohorts':defaultdict(lambda:defaultdict(Counter)),'probe':defaultdict(lambda:defaultdict(lambda:defaultdict(Counter)))})
      for ph in d['phases']:
        for r in ph['groups']:
          for m,a in r['arms'].items():
            x=g['cohorts'][r['cohort']][m];x.update(groups=1,groups_gt2=a['unique_spikes']>2,groups_all6=a['unique_spikes']==6,unique_spikes_sum=a['unique_spikes'],unique_mesh_sum=a['unique_mesh'],unique_mesh_support_sum=a['unique_mesh_support'],unique_final_source_sum=a['unique_final_source'],pairs=a['pairs'],matched_pairs=a['matched_pairs'],spike_diff=a['spike_diff'],equal_count_spike_diff=a['equal_count_spike_diff'],mesh_diff=a['mesh_diff'],equal_count_mesh_diff=a['equal_count_mesh_diff']);x['max_unique_spikes']=max(x['max_unique_spikes'],a['unique_spikes']);x['max_unique_mesh']=max(x['max_unique_mesh'],a['unique_mesh'])
      for m,cc in d['diagnostic_probe'].items():
        for c,tt in cc.items():
          for t,aa in tt.items():
            for a,x in aa.items():g['probe'][c][m][t+'_'+a].update(x)
    return dict(actual_ticks=total,groups=groups)

def aplastic(panels):
    groups={};total=0;rows=[]
    for d in panels:
      steps=d['collection']['active']['ticks']+d['collection']['uniform']['ticks']+sum(x['actual_ticks'] for x in d['campaigns'])
      if steps!=d['actual_ticks']:raise ValueError('active plastic physical budget')
      total+=steps;rows.append(dict(seed=d['seed'],selection=d['selection'],matched_norms=d['matched_norms'],active_ticks=d['collection']['active']['ticks'],uniform_ticks=d['collection']['uniform']['ticks']))
      for c in d['campaigns']:
        g=groups.setdefault(c['cohort'],defaultdict(Counter));z=partition(c,'plastic')
        for m,a in z['arms'].items():g[m].update({k:a[k] for k in ('role_pairs','role_diff','equal_count_pairs','bits','neutral_bits','spikes')})
    return dict(actual_ticks=total,panels=rows,groups=groups)

def context_alignment(panels):
    groups={};total=0
    for d in panels:
      steps=d['history_ticks']+sum(sum(len(g['rows'])*2*len(g['rows'][0]['arms']) for g in r['groups']) for r in d['phases'])
      if steps!=d['actual_ticks']:raise ValueError('context physical ticks')
      total+=steps
      for r in d['phases']:
        for g in r['groups']:
          for m,v in g['arms'].items():
            a=groups.setdefault(m,dict(pairs=0,distinct=0,equal_count=0,spike_cosines=[],mesh_cosines=[],equal_count_spike_cosines=[]))
            for z in g['rows']:
              x=z['arms'][m];a['pairs']+=1;a['distinct']+=x['spike_bits']>0;a['equal_count']+=x['spike_bits']>0 and x['equal_count']
            a['spike_cosines'].extend(x['cosine'] for x in v['spike_alignment']);a['equal_count_spike_cosines'].extend(x['cosine'] for x in v['spike_alignment'] if x['equal_count_both'])
            for x in v['mesh_alignment']:
              i,j=x['pair'];
              if min(g['rows'][i]['arms'][m]['mesh_normalized_distance'],g['rows'][j]['arms'][m]['mesh_normalized_distance'])>1e-5:a['mesh_cosines'].append(x['cosine'])
    summary={}
    for m,a in groups.items():
      z={k:a[k] for k in ('pairs','distinct','equal_count')}
      for k in ('spike_cosines','mesh_cosines','equal_count_spike_cosines'):
        v=a[k];z[k]=dict(n=len(v),mean=float(np.mean(v)) if v else None,positive=sum(x>1e-8 for x in v),negative=sum(x<-1e-8 for x in v),zero=sum(abs(x)<=1e-8 for x in v))
      summary[m]=z
    return dict(actual_ticks=total,seeds=[d['seed'] for d in panels],arms=summary)

def aggregate(paths):
    g=defaultdict(list);native=[]
    for p in paths:
        name=p.name;kind='forecast_eval' if name.startswith('forecast_eval_') else name.split('_')[0]
        if kind in ('global','scale'):native.append(p)
        else:g[kind].append(load(p))
    out={};total=0
    if native:out['native']=core_aggregate(native);total+=out['native']['actual_ticks']
    if g['active']:out['active']=active(g['active']);total+=out['active']['actual_ticks']
    if g['history']:out['history']=history(g['history']);total+=out['history']['actual_ticks']
    selected=set()
    if g['traj']:out['trajectory'],selected=trajectories(g['traj']);total+=out['trajectory']['actual_ticks']
    if g['mediation']:out['mediation']=mediation(g['mediation'],selected);total+=out['mediation']['actual_ticks']
    if g['forecast']:out['forecast']=forecasts(g['forecast'],g['forecast_eval']);total+=out['forecast']['actual_ticks']
    if g['atlas']:out['atlas']=atlas(g['atlas']);total+=out['atlas']['actual_ticks']
    if g['aplastic']:out['aplastic']=aplastic(g['aplastic']);total+=out['aplastic']['actual_ticks']
    if g['context']:out['context']=context_alignment(g['context']);total+=out['context']['actual_ticks']
    return dict(actual_ticks=total,**out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(aggregate(a.paths),indent=2,allow_nan=False))
