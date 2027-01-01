"""Aggregate exact attempted owner and carrier denominators, actual vs
speculative computation and strict branch/current local controls."""
import argparse,json
from pathlib import Path
from statistics import median
def run(directory):
 ds=[json.loads((directory/f'{s}.json').read_bytes()) for s in (28221,28223,28227)]
 rows=[];stats={}
 for d in ds:
  rows.append(dict(seed=d['seed'],status=d['status'],committed=d['physical_ticks'],carrier=d['carrier_committed'],speculative=d['preview_ticks']))
  for a in d['attempts']:
   for mode,r in a['arms'].items():
    s=stats.setdefault(mode,dict(qualified=0,attempted=0,committed=0,speculative=0,selected=0,max_field_error=0,tonic_units=0,branch_mass=[],measured_sec=0.,wall_actual_sec=0.,wall_preview_sec=0.,actual_route_counts=[],preview_counts=[]))
    s['attempted']+=1;s['qualified']+=r['field']['status']=='qualified_support_assisted';s['committed']+=r['physical_ticks'];s['speculative']+=r['preview_ticks'];s['selected']+=sum(z['selected'] is not None for z in r['records']);s['max_field_error']=max(s['max_field_error'],r['field']['max_error']);s['tonic_units']+=r['tonic_spent_units'];s['branch_mass'].append(r['spent']);s['actual_route_counts'].append(r['route_ticks']);s['preview_counts'].append(r['preview_ticks']);s['wall_actual_sec']+=sum(z['actual_seconds'] for z in r['records']);s['wall_preview_sec']+=sum(z['preview_seconds'] for z in r['records']);s['measured_sec']=s['wall_actual_sec']+s['wall_preview_sec']
 return dict(owners=rows,total_committed=sum(z['committed'] for z in rows),total_carrier=sum(z['carrier'] for z in rows),total_speculative=sum(z['speculative'] for z in rows),modes=stats)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=run(a.directory);a.out.write_text(json.dumps(d,indent=2));print(json.dumps(d))
