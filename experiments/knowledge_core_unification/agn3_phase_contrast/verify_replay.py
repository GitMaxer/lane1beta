"""Recompute posthoc direction replay result without raw traces."""
import argparse,json,lzma
from pathlib import Path

def verify(paths):
 r=[json.loads(lzma.open(p,'rt').read() if p.suffix=='.xz' else p.read_text()) for p in paths]
 for x in r:
  if not x['posthoc'] or x['actual_ticks']!=x['history_ticks']+4*len(x['rows']):raise ValueError('replay budget')
  for z in x['rows']:
   for s in ('same_source_A','same_source_B'):
    c=z[s]['comparison']['counts'];v=z[s]['comparison'];
    if c['positive_matched']!=c['common_slots'] or c['unmatched_slots'] or not v['same_sensory'] or not v['same_route']:raise ValueError('replay source or contacts')
   if z['full_direction_swap'] != bool(z['original_role_distance']>0 and z['replayed_A_to_original_B']==0 and z['replayed_B_to_original_A']==0):raise ValueError('swap mismatch')
 return dict(actual_ticks=sum(x['actual_ticks'] for x in r),pairs=sum(len(x['rows']) for x in r),positive_reproduced=sum(z['original_role_distance']>0 for x in r for z in x['rows']),full_direction_swap=sum(z['full_direction_swap'] for x in r for z in x['rows']),negative_stayed_equal=sum(z['original_role_distance']==0 and z['original_A_to_replayed_A']==0 and z['original_B_to_replayed_B']==0 for x in r for z in x['rows']),max_errors=[max(z[s]['max_errors'][i] for x in r for z in x['rows'] for s in ('same_source_A','same_source_B')) for i in range(3)])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.write_text(json.dumps(verify(a.paths),indent=2))
