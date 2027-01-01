"""Post-seal exact full-vocab score reconstruction from local actual A/D sparse
candidate; no held fitting. Local matrices never copied to deliverables."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from .audit import unpack,geometry

def audit(c,e,A,D):
 assert c['A_sha']==data_sha256(A) and e['seal']['direct_sha']==data_sha256(D) and e['seal']['held_candidates_not_tuned']
 first=e['arms']['direct_margin'];fit=e['fit'].get('direct_joint',e['fit']['direct_content']);targets={r['id']:t for r,t in zip(c['new_rows'],c['new_first_teacher_tokens'],strict=True)};oldtarget=next(r['selected'] for r in c['old_rows'] if r['position']==0);src_teacher={s['id']:(oldtarget if s['phase']=='A' else c['new_first_teacher_tokens'][0]) for s in c['sources']};out=dict(seed=c['seed'],postseal=True,fit_score_sha_exact=0,held_score_sha_exact=0,held_geometry=geometry(first,c['held']),fit=[],held=[])
 def margin(v,M,t):
  scores=v@M;other=scores.clone();other[t]=-torch.inf;return float(scores[t]-other.max())
 for name,r,cs in [('fit',fit,c['fits']),('held',first,c['held'])]:
  ids={x['id']:x for x in cs};complete={x['case_id']:x['completed_correct'] for x in r['report']['rows']}
  for x in r['rows']:
   v=torch.from_numpy(unpack(x['x']).copy());scores=v@D;assert data_sha256(scores)==x['scores_sha'];out[name+'_score_sha_exact']+=1
   source=ids[x['id']]['source'];t=src_teacher[source] if x['position']==0 else 50256
   # EOS target evidence only if actual case completed correctly after content.
   out[name].append(dict(id=x['id'],source=source,position=x['position'],teacher=t,selected=x['selected'],correct=complete[x['id']],margin_A=margin(v,A,t),margin_D=margin(v,D,t)))
 for case in c['held']:
  x=next(r for r in first['rows']if r['id']==case['id'] and r['position']==0);v=unpack(x['x']).astype(float);matches=[unpack(r['x']).astype(float) for r in fit['rows'] if r['position']==0 and next(z['source'] for z in c['fits'] if z['id']==r['id'])==case['source']];assert matches
  row=next(z for z in out['held'] if z['id']==case['id'] and z['position']==0);row['min_FIT_same_source_l2']=min(float(np.linalg.norm(v-y))for y in matches);row['matches_actual_FIT_row']=any(np.array_equal(v,y) for y in matches)
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('eval',type=Path);p.add_argument('--abp',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);c=json.loads(a.capture.read_text());e=json.loads(a.eval.read_text());A=torch.load(a.abp,weights_only=False,map_location='cpu')['A'];candidate=torch.load(a.candidate,weights_only=False,map_location='cpu');assert candidate['base_sha']==data_sha256(A);D=A.clone();D[:,list(candidate['columns'])]=candidate['candidate_columns'];a.out.write_text(json.dumps(audit(c,e,A,D),indent=2,allow_nan=False)+'\n')
