"""Existing actual own current bases only; hypothetical common real-dose
inputs. Paired replay conditional on same observed base, not proof of
hypothetical future trajectories or physical efficacy."""
import argparse,json
from pathlib import Path
from fractions import Fraction as F
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import unpack
from experiments.knowledge_core_unification.yellow.y505.lattice import exact
from experiments.knowledge_core_unification.yellow.y506.common import common

def audit(path):
 raw=path.read_bytes();doc=json.loads(raw);assert doc['status']=='complete';rows=[];pairs=[]
 for attempt in doc['attempts']:
  for rep,rr in attempt['representations'].items():
   pair={}
   for mode,arm in rr['arms'].items():
    for record in arm['records']:
     rc=record['receipt']
     for z,d in enumerate(rc['deliveries']):
      idx=rc['decision']['batches'][z]
      if d is None or idx is None:continue
      batch=rr['plan']['batches'][z][idx];a=unpack(batch['correct']);b=unpack(batch['sham'])
      assert np.array_equal(unpack(rc['decision']['targets'][z]),a if mode=='correct' else b)
      x=unpack(d['base']).reshape(a.shape);ya,yb,r=common(x,a,b);ok=r['status']=='exact_common'
      assert sum((exact(v)-exact(p) for p,v in zip(x,ya)),F(0))==sum((exact(v)-exact(p) for p,v in zip(x,yb)),F(0))==F(*r['actual'])
      ma=max(abs(exact(v)-exact(p)-exact(t)) for p,v,t in zip(x,ya,a))
      mb=max(abs(exact(v)-exact(p)-exact(t)) for p,v,t in zip(x,yb,b))
      row=dict(source=attempt['source'],representation=rep,mode=mode,zone=z,batch=idx,tick=rc['decision']['tick'],base_sha=r['base_sha'],old_status=d['status'],old_receipt_sha=rc['chain'],new_sha=r['sha'],status=r['status'],nominal_error=float(F(*r['nominal_error'])),max_coordinate_error=float(max(ma,mb)),nominal=r['nominal'],actual=r['actual'],contrast=not np.array_equal(ya,yb),correct_input_sha=r['correct_input_sha'],sham_input_sha=r['sham_input_sha'])
      rows.append(row);key=(row['tick'],z,idx);pair.setdefault(key,{})[mode]=row
   for key,r in pair.items():
    c=r.get('correct');s=r.get('sham');same=bool(c and s and c['base_sha']==s['base_sha']);both=bool(c and s and c['status']==s['status']=='exact_common')
    if same:
     assert c['new_sha']==s['new_sha']
    pairs.append(dict(source=attempt['source'],representation=rep,tick=key[0],zone=key[1],batch=key[2],both_observed=bool(c and s),same_current_base=same,both_feasible=both,exact_same_dose=bool(both and c['actual']==s['actual']),same_base_contrasting=bool(same and both and c['contrast'])))
 return dict(seed=doc['seed'],raw_sha=sha256(raw).hexdigest(),rows=rows,pairs=pairs)

def main():
 p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();owners=[audit(a.directory/f'{seed}.json') for seed in (28031,28033,28037)];rows=[r for o in owners for r in o['rows']];ok=[r for r in rows if r['status']=='exact_common'];pairs=[r for o in owners for r in o['pairs']]
 summary=dict(attempts=len(rows),feasible=len(ok),rescue_old_numeric_refusal=sum(r['old_status']!='exact' for r in ok),failed_old_fp32=sum(r['old_status']=='exact' and r['status']!='exact_common' for r in rows),max_nominal_error=max((abs(r['nominal_error']) for r in ok),default=0),max_coordinate_error=max((r['max_coordinate_error'] for r in ok),default=0),pair_attempts=len(pairs),pairs_both_observed=sum(p['both_observed'] for p in pairs),same_current_base=sum(p['same_current_base'] for p in pairs),same_base_both_feasible=sum(p['same_current_base'] and p['both_feasible'] for p in pairs),same_base_contrasting=sum(p['same_base_contrasting'] for p in pairs),any_current_base_both_feasible_same_dose=sum(p['exact_same_dose'] for p in pairs))
 a.out.write_text(json.dumps(dict(scope='archive math only, no physical intervention or future state claim',summary=summary,owners=owners),separators=(',',':'),allow_nan=False)+'\n');print(summary)
if __name__=='__main__':main()
