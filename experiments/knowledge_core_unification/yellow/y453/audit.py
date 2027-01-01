import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y437.audit import unpack

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();rows=[]
 for f in a.inputs:
  x=json.loads(f.read_text());assert x['status']=='complete';physical=sum(t['ticks'] for t in x['train'])+sum(r['report']['physical_ticks'] for r in x['read'].values());rr={}
  for phase,r in x['read'].items():
   assert r['rollback_exact'] and r['report']['registered_vocab_count']==50257
   first=[z for z in r['rows'] if z['position']==0];assert len(first)==2
   u,v=(unpack(z['x']).astype(float) for z in first);assert u.shape==v.shape
   rr[phase]=dict(first_rows_equal=bool(np.array_equal(u,v)),first_difference=float(np.linalg.norm(u-v)),first_cosine=float(np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-30)),first_rank=int(np.linalg.matrix_rank(np.stack([u,v]))),outputs=[dict(id=q['case_id'],output=q['observed_output'],correct=q['completed_correct'],eos=q['learned_eos'],immediate_eos=q['immediate_eos'],first_eos_margin=q['raw_decisions'][0]['raw_eos'].get('eos_margin')) for q in r['report']['rows']])
  p=[next(q for q in reversed(x['preparation']) if q['prompt']==c['test']) for c in x['cases']];raw=[q['raw']['sha'] for q in x['cleanup'][-2:]];sel=[q['selected']['sha'] for q in x['cleanup'][-2:]]
  r=dict(seed=x['seed'],arm=x['arm'],physical_ticks=physical,train=x['train'],read=rr,held_prepared_equal=p[0]['query']['sha']==p[1]['query']['sha'],held_prepared_difference=float(np.linalg.norm(unpack(p[0]['query']).astype(float)-unpack(p[1]['query']).astype(float))),held_cleanup_last_two_raw_equal=raw[0]==raw[1],held_cleanup_last_two_selected_equal=sel[0]==sel[1],raw_sha=sha256(f.read_bytes()).hexdigest());rows.append(r);print(r['seed'],r['arm'],physical,r['read']['B']['first_difference'],r['held_prepared_difference'],r['held_cleanup_last_two_raw_equal'],r['held_cleanup_last_two_selected_equal'],flush=True)
 a.out.write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main()
