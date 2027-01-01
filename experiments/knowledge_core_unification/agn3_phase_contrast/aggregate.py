"""Recalculate phase, local-contact and conserved-readout metrics from receipts."""
from __future__ import annotations
import argparse,json,lzma
from collections import Counter
from pathlib import Path
import numpy as np

def load(p):
 return json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text())
def panel(d,kind):
 cs=[c for ph in d['phases'] for c in ph['cases']]; arms=tuple(cs[0]['arms']);phases=d['phases'];n=len(cs)
 expected=d['history_ticks']+n*len(arms)
 if d['actual_ticks']!=expected or d['history_ticks']!=phases[-1]['prefix_ticks']:raise ValueError('physical budget')
 byarm={};comp={}
 for m in arms:
    rows=[c['arms'][m] for c in cs];pair=[];equal_count=0;paired_dose=0;spike_bits=0
    for ph in phases:
      for p in ph['role_pairs']:
        a,b=(ph['cases'][i]['arms'][m] for i in p['pair']);r=p['arms'][m];c=r['counts'];
        if not r['same_sensory'] or not r['same_route']:raise ValueError('same-cue role pair changed route')
        if c['whole_spike_changed']>0:
          pair.append(dict(prefix_ticks=ph['prefix_ticks'],pair=p['pair'],bits=c['whole_spike_changed'],counts=[a['spike_count'],b['spike_count']]))
          equal_count+=a['spike_count']==b['spike_count']
        paired_dose+=c['positive_matched'];spike_bits+=c['whole_spike_changed']
    g=[x['min_open_abs_margin'] for x in rows if x['min_open_abs_margin'] is not None];
    byarm[m]=dict(spikes=sum(r['spike_count'] for r in rows),open=sum(r['counts'].get('open',0) for r in rows),negative=sum(r['counts'].get('negative',0) for r in rows),plateaux=sum(r['counts'].get('plateaux',0) for r in rows),mean_g_tree=float(np.mean([r['mean_g_tree'] for r in rows])),mean_load=float(np.mean([r['load'] for r in rows])),mean_energy=float(np.mean([r['mean_energy'] for r in rows])),min_open_abs_margin=min(g) if g else None,role_pairs=len(phases)*3,role_pair_diff=len(pair),matched_role_slots=paired_dose,count_matched_role_diff=equal_count,role_spike_bits=spike_bits,events=pair)
 for m in (['typed_vs_flat'] if kind=='phase' else list(cs[0]['comparisons'])):
    rs=[c[m] if m in c else c['comparisons'][m] for c in cs];co=Counter();mx=Counter();
    for r in rs:
      c=r['counts'];
      if not r['same_route'] or c['unmatched_slots'] or c['positive_matched']!=c['common_slots']:raise ValueError('actual paired contact dose')
      co.update(c);mx.update({k:0 for k in r['maximum']})
      for k,v in r['maximum'].items():mx[k]=max(mx[k],v)
    comp[m]=dict(counts=dict(co),maximum=dict(mx))
 if kind=='phase':
    if not all(c['stock_disabled_exact'] for c in cs):raise ValueError('disabled parity')
    if any(c['arms']['stock']!=c['arms']['disabled'] for c in cs):raise ValueError('stock-disabled aggregate changed')
 extra={}
 if kind=='orientation':
    extra['raw_correction_mean']={m:float(np.mean([r['norm'] for c in cs for r in c['raw_local'][m]])) for m in arms if m!='stock'}
 if kind=='conserved':
    rr=[r for c in cs for r in c['conserved']];extra=dict(admitted=sum(r['angle']>0 for r in rr),slots=len(rr),max_sum_error=max(abs(r['norms'][m]['sum']-r['norms']['typed']['sum']) for r in rr for m in arms[2:]),max_l2_error=max(abs(r['norms'][m]['l2']-r['norms']['typed']['l2']) for r in rr for m in arms[2:]),max_matched_delta_error=max(abs(r['norms'][arms[2]]['delta_norm']-r['norms'][arms[3]]['delta_norm']) for r in rr),max_delta_norm=max(r['norms'][arms[2]]['delta_norm'] for r in rr))
 return dict(seed=d['seed'],centered=d['centered'],actual_ticks=d['actual_ticks'],history_ticks=d['history_ticks'],cases=n,arms=byarm,comparisons=comp,**extra)

def aggregate(paths):
 groups={};panels=[]
 for p in sorted(paths):
  kind='orientation' if p.name.startswith('orient_') else 'conserved' if p.name.startswith('conserved_') else 'phase';d=load(p);a=panel(d,kind);key=kind+('_centered' if d['centered'] else '_stock');groups.setdefault(key,[]).append(a);panels.append(dict(kind=kind,**a))
 result={}
 for k,g in groups.items():
  a={};rows=sum(x['cases'] for x in g)
  for m in g[0]['arms']:
    rs=[x['arms'][m] for x in g];a[m]={n:sum(r[n] for r in rs) for n in ('spikes','open','negative','plateaux','role_pairs','role_pair_diff','matched_role_slots','count_matched_role_diff','role_spike_bits')};a[m].update({n:sum(x['cases']*x['arms'][m][n] for x in g)/rows for n in ('mean_g_tree','mean_load','mean_energy')});a[m]['positive_seeds']=sum(r['role_pair_diff']>0 for r in rs);a[m]['events']=[dict(seed=x['seed'],**e) for x in g for e in x['arms'][m]['events']]
  c={}
  for m in g[0]['comparisons']:
    rs=[x['comparisons'][m] for x in g];co=Counter();mx={}
    for r in rs:
      co.update(r['counts']);
      for n,v in r['maximum'].items():mx[n]=max(mx.get(n,0),v)
    c[m]=dict(counts=dict(co),maximum=mx)
  z=dict(seeds=[x['seed'] for x in g],actual_ticks=sum(x['actual_ticks'] for x in g),history_ticks=sum(x['history_ticks'] for x in g),cases=rows,arms=a,comparisons=c)
  if 'raw_correction_mean' in g[0]:z['raw_correction_mean']={m:sum(x['cases']*x['raw_correction_mean'][m] for x in g)/rows for m in g[0]['raw_correction_mean']}
  if 'admitted' in g[0]:z.update(admitted=sum(x['admitted'] for x in g),slots=sum(x['slots'] for x in g),**{m:max(x[m] for x in g) for m in ('max_sum_error','max_l2_error','max_matched_delta_error','max_delta_norm')})
  result[k]=z
 return dict(actual_ticks=sum(x['actual_ticks'] for x in panels),panels=panels,groups=result)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(aggregate(a.paths),indent=2,allow_nan=False))
