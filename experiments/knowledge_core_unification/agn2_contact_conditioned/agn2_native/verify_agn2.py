"""Recompute assigned and measured native denominators from aggregate receipts."""
from collections import Counter,defaultdict
import json,argparse
from pathlib import Path

def verify(rows):
 totals=Counter();groups=defaultdict(lambda:dict(metrics=Counter(),arms=defaultdict(Counter),compare=defaultdict(Counter),role=defaultdict(Counter),max=defaultdict(Counter),ranges=defaultdict(dict)))
 for r in rows:
  totals['panels']+=1;totals['ticks']+=r['actual_ticks'];totals['cases']+=len(r['cases']);totals['stock_disabled_exact']+=r['stock_disabled_exact'];g=groups[str(r['c_m'])];g['metrics']['owners']+=1;g['metrics']['ticks']+=r['actual_ticks'];g['metrics']['cases']+=len(r['cases']);g['metrics']['stock_disabled_exact']+=r['stock_disabled_exact'];spent=0
  for x in r['cases']:
   g['metrics']['first_positive_matched']+=x['pair_first_matched'];assert x['stock_disabled_exact']
   for name,a in x['arms'].items():
    c=g['arms'][name];c.update(a['counts']);spent+=a['clock_ticks'];
    for k in ('clock_ticks','spikes','atp_drop_sum','ado_rise_sum','physical_ms'):c[k]+=a[k]
    rr=g['ranges'][name]
    for k,v in {**a['ranges'],'negative_headroom':a['negative_headroom'],'positive_headroom':a['positive_headroom'],'dose':a['dose']}.items():
     if not v['n']:continue
     z=rr.setdefault(k,dict(n=0,sum=0.,min=float('inf'),max=-float('inf')));z['n']+=v['n'];z['sum']+=v['mean']*v['n'];z['min']=min(z['min'],v['min']);z['max']=max(z['max'],v['max'])
   for name,a in x['comparisons'].items():
    g['compare'][name].update(a['counts'])
    for k,v in a['maximum'].items():g['max'][name][k]=max(g['max'][name][k],v)
  assert spent==r['actual_ticks'];
  for p in r['role_pairs']:
   for name,a in p['arms'].items():
    c=g['role'][name];c.update(a['counts']);c['assigned_pairs']+=1;c['same_sensory_pairs']+=a['same_sensory'];c['spike_distinct_pairs']+=a['counts']['whole_spike_changed']>0
    for k,v in a['maximum'].items():g['max']['role_swap_'+name][k]=max(g['max']['role_swap_'+name][k],v)
 for g in groups.values():
  for a in g['ranges'].values():
   for z in a.values():z['mean']=z.pop('sum')/z['n']
 return dict(metrics=dict(totals),operating_points=groups)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(verify([json.loads(r.read_text()) for r in a.paths]),indent=2,allow_nan=False))
