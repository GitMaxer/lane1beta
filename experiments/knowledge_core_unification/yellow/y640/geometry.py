"""Read-only actual first-row/mixed-pole/Mesh event geometry across acute swaps."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack

def first(r):return {z['id']:z for z in r['rows'] if z['position']==0}
def vec(v):return unpack(v).reshape(-1).astype('f8')
def norm(v):return float(np.linalg.norm(v))
def stats(v):return None if not v else dict(min=float(min(v)),mean=float(np.mean(v)),max=float(max(v)))
def compare(base,arm,ref):
 b=first(base['read']);a=first(arm['read']);assert b.keys()==a.keys();bt={z['case_id']:r for z,r in zip(base['read']['report']['rows'],base['transport'],strict=True)};at={z['case_id']:r for z,r in zip(arm['read']['report']['rows'],arm['transport'],strict=True)};out={}
 for group,ids in [('old',[k for k in b if k in ref]),('new',[k for k in b if k not in ref])]:
  if not ids:continue
  rows=[]
  for k in ids:
   x=vec(b[k]['x']);y=vec(a[k]['x']);u=bt[k];v=at[k];assert u['source_pin']==v['source_pin'] and u['generation']==v['generation'] and u['lexical_sha']==v['lexical_sha'];r=dict(feature_delta=norm(y-x),pattern_delta=norm(y[:512]-x[:512]),rate_delta=norm(y[512:]-x[512:]),mixed_pole_delta=norm(vec(u['mixed'])-vec(v['mixed'])),stock_pole_delta=norm(vec(u['stock_pole'])-vec(v['stock_pole'])),mixed_exact=u['mixed']['sha']==v['mixed']['sha'],mesh_base=b[k]['mesh_events'],mesh_arm=a[k]['mesh_events'],event_exact=(b[k]['event'],b[k]['native_eventful'])==(a[k]['event'],a[k]['native_eventful']))
   if k in ref:r.update(base_distance_to_original_A=norm(x-ref[k]),arm_distance_to_original_A=norm(y-ref[k]))
   rows.append(r)
  out[group]=dict(cases=len(rows),feature_delta=stats([r['feature_delta'] for r in rows]),pattern_delta=stats([r['pattern_delta'] for r in rows]),rate_delta=stats([r['rate_delta'] for r in rows]),mixed_pole_delta=stats([r['mixed_pole_delta'] for r in rows]),stock_pole_delta=stats([r['stock_pole_delta'] for r in rows]),mixed_exact=sum(r['mixed_exact'] for r in rows),mesh_base=stats([r['mesh_base'] for r in rows]),mesh_arm=stats([r['mesh_arm'] for r in rows]),mesh_count_exact=sum(r['mesh_base']==r['mesh_arm'] for r in rows),event_exact=sum(r['event_exact'] for r in rows),base_distance_to_original_A=stats([r['base_distance_to_original_A'] for r in rows if 'base_distance_to_original_A'in r]),arm_distance_to_original_A=stats([r['arm_distance_to_original_A'] for r in rows if 'arm_distance_to_original_A'in r]))
 return out

def run(path):
 raw=path.read_bytes();x=json.loads(raw);ref={k:vec(v['x']) for k,v in first(x['A_original_baseline']).items()};result=dict(scope='actual matched first decoder coordinates and typed pole/Mesh winner counts, no native ticks or row/weight publication',raw_sha=sha256(raw).hexdigest(),B_swaps=[],A_swaps=[])
 for r in x['B_swaps']:result['B_swaps'].append(dict(group=r['group'],status=r['status'],geometry=compare(x['B_rest_Astar'],r['native'],ref) if r['status']=='complete' else None))
 for r in x.get('A_swaps',[]):result['A_swaps'].append(dict(group=r['group'],status=r['status'],geometry=compare(x['A_requalified_baseline'],r['native'],ref) if r['status']=='complete' else None))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.write_text(json.dumps(run(a.archive),indent=2,allow_nan=False))
