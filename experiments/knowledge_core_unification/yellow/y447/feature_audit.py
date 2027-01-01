"""Validate actual read vector and native decisions. Optional local original
three-matrix snapshots permit exact independent score reconstruction; repository
receipt tests never require these ~100MB each local files.
"""
from hashlib import sha256
from pathlib import Path
import argparse,json
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

def unpack(x):
 b=bytes.fromhex(x['data']);assert sha256(b).hexdigest()==x['sha'];return np.frombuffer(b,dtype=x['dtype']).reshape(x['shape'])

def audit(doc,matrices=None):
 mapping={'A_native':'A','B_native':'B','B_rest_A_projector':'A','A_rest_B_projector':'B'};out=dict(seed=doc['seed'],rows=0,local_matrix_reconstruction=matrices is not None,verified=0,acquired_old_content=0,acquired_old_eos=0,counterfactual_old_content=0,counterfactual_old_eos=0,failed_control=0,rows_by_evaluation={})
 token_sha=data_sha256(list(range(50257)))
 if matrices is not None:
  for n,m in matrices.items():assert m['token_sha']==token_sha and m['digest']==data_sha256(tuple(m['values'][k] for k in ('w_projector','mesh_vector_encoder','temporal_encoder')))
  hashes={n:data_sha256(m['values']['w_projector']) for n,m in matrices.items()}
 for key,ev in doc['evaluations'].items():
  actual=ev['actual_decoder_rows'];native=[(r,d) for r in ev['report']['rows'] for d in r['raw_decisions']];assert len(actual)==len(native)
  out['rows_by_evaluation'][key]=len(actual);out['rows']+=len(actual)
  for f,(r,d) in zip(actual,native,strict=True):
   x=unpack(f['decoder_input']);raw=unpack(f['features']);assert x.shape==raw.shape==(516,) and np.isfinite(x).all() and np.isfinite(raw).all();assert f['ordered_token_sha']==token_sha and f['exact_projector_scores']
   assert f['case_id']==r['case_id'] and f['position']==d['position'] and f['native_selected']==d['selected'] and f['native_observation']==d['physical_observation'] and f['native_raw_eos']==d['raw_eos'] and f['native_eventful']==d['eventful'] and f['completed_correct']==r['completed_correct']
   if d['eventful']:assert f['raw_argmax']==d['argmax']
   if matrices is not None:
    n=mapping[key];assert f['projector_sha']==hashes[n];W=matrices[n]['values']['w_projector'];z=torch.from_numpy(x.copy());scores=(z.to(W)@W).to(z)
    assert data_sha256(scores)==f['raw_scores_sha'] and int(scores.argmax())==f['raw_argmax'] and float(scores[50256])==f['raw_eos_score'] and float(scores.max())==f['raw_winner_score']
    out['verified']+=1
   if r['family_id']=='A' and r['completed_correct']:
    label='eos' if d['selected']==50256 else 'content';tag='acquired' if key=='A_native' else 'counterfactual';out[f'{tag}_old_{label}']+=1
   else:out['failed_control']+=1
 return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--local-A',type=Path);p.add_argument('--local-B',type=Path);a=p.parse_args();torch.set_num_threads(1)
 if bool(a.local_A)!=bool(a.local_B):raise ValueError('both local matrices required')
 m=None if not a.local_A else {n:torch.load(p,weights_only=False,map_location='cpu') for n,p in [('A',a.local_A),('B',a.local_B)]};a.out.write_text(json.dumps(audit(json.loads(a.input.read_text()),m),indent=2,allow_nan=False)+'\n')
