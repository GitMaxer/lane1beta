"""Independent actual reciprocal named-encoder audit and compact metrics."""
import argparse,json
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y466.audit import _rows
from experiments.knowledge_core_unification.yellow.y443.state import _masked
from ziwago.organism.trainer_handoff import data_sha256
from .encoder_panel import NAMES,same_read

def digest(x):return sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def replace(state,vals):
 s=dict(state);s['spiking_language_loop']=dict(state['spiking_language_loop']);s['spiking_language_loop'].update(vals);return s

def audit(path,prior_path):
 raw=path.read_bytes();x=json.loads(raw);prior=json.loads(prior_path.read_bytes());p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');W0,Aorig,A,B=p['W0'],p['Aorig'],p['A'],p['B'];assert data_sha256(A)==x['corrected_A_sha'] and data_sha256(B)==p['B_sha'];sa=torch.load(path.with_suffix('.A_checkpoint_local.pt'),weights_only=False,map_location='cpu');sb=torch.load(path.with_suffix('.B_checkpoint_local.pt'),weights_only=False,map_location='cpu');ac=x['A_checkpoint'];bc=x['B_checkpoint'];ae={k:sa['spiking_language_loop'][k] for k in NAMES};be={k:sb['spiking_language_loop'][k] for k in NAMES};assert all(data_sha256(ae[k])==ac['encoder_sha'][k] and data_sha256(be[k])==bc['encoder_sha'][k] for k in NAMES)
 ae0=sa['spiking_language_loop'].get('decoder_axis');be0=sb['spiking_language_loop'].get('decoder_axis');assert (ae0 is not None)==ac['axis_present'] and (be0 is not None)==bc['axis_present'];assert (None if ae0 is None else data_sha256(ae0))==ac['axis_sha'] and (None if be0 is None else data_sha256(be0))==bc['axis_sha'];assert data_sha256(sa['spiking_language_loop']['w_projector'])==ac['projector_sha']==data_sha256(A) and data_sha256(sb['spiking_language_loop']['w_projector'])==bc['projector_sha']==data_sha256(B)
 baseA=sa;baseB=replace(sb,{'w_projector':A});hashA=data_sha256(baseA);hashB=data_sha256(baseB);exact_snapshots=hashA==ac['owner_sha'] and data_sha256(sb)==bc['owner_sha'];assert exact_snapshots,'export checkpoint exact snapshot hash';ticks=sum(z['ticks'] for z in x['training']);attempts=0;scores=[];target=x['target_token_ids'][0][0];ids=[v['case_id'] for v in x['A_original_baseline']['report']['rows']];refrows={r['id']:unpack(r['x']).reshape(-1).astype('f8') for r in x['A_original_baseline']['rows'] if r['position']==0};out=dict(seed=x['seed'],status=x['status'],raw_sha=sha256(raw).hexdigest(),prior_sha=sha256(prior_path.read_bytes()).hexdigest(),A_repair_prior_exact=x['A_repair']['seal']['prior_C_exact'],corrected_A_to_B_stock_cap=x['corrected_A_to_B_stock_cap'],encoder_comparison=x['encoder_comparison'],decoder_axis=dict(A_present=ac['axis_present'],B_present=bc['axis_present'],A_sha=ac['axis_sha'],B_sha=bc['axis_sha'],byte_exact=ac['axis_sha']==bc['axis_sha']),exact_checkpoint_hashes=exact_snapshots,B_stock_parity=x.get('B_stock_parity'),B_prior_parity=x.get('B_prior_parity'),B_restored_exact=x.get('B_restored_exact'),reciprocal_A_checkpoint_exact=x.get('reciprocal_A_checkpoint_exact'),reciprocal_A_baseline_parity=x.get('reciprocal_A_baseline_parity'),reciprocal_refused=x.get('reciprocal_refused'),B_swaps=[],A_swaps=[])
 for k in NAMES:assert abs(float((ae[k].double()-be[k].double()).norm())-x['encoder_comparison'][k]['delta'])<1e-10
 def read(r,W,label):
  nonlocal ticks,attempts
  _rows(r);ticks+=r['report']['physical_ticks'];attempts+=len(r['report']['rows']);first={};outcounts={}
  for z in r['rows']:
   xx=torch.from_numpy(unpack(z['x']).copy());sc=xx@W;assert data_sha256(sc)==z['scores_sha'] and int(sc.argmax())==z['winner'];scores.append((label,z['id'],z['position'],z['scores_sha']))
   if z['position']==0:
    own=float(sc[target]);sc[target]=-torch.inf;v=dict(eventful=z['event'] and z['native_eventful'],shared_first=int(z['selected'])==target,margin=own-float(sc.max()),mesh_events=z['mesh_events'],row_sha=z['x']['sha']);
    if z['id'] in refrows:v['distance_to_Arest']=float(np.linalg.norm(unpack(z['x']).astype('f8')-refrows[z['id']]))
    first[z['id']]=v
  for phase in ('A','B'):
   rr=[z for z in r['report']['rows'] if (z['case_id'] in ids)==(phase=='A')];f=[first[z['case_id']] for z in rr if z['case_id'] in first];outcounts[phase]=dict(attempts=len(rr),complete=sum(z['completed_correct'] for z in rr),natural_eos=sum(z['learned_eos'] for z in rr),first_shared=sum(z['shared_first'] for z in f),first_eventful=sum(z['eventful'] for z in f),shared_margins=[z['margin'] for z in f],mesh_events=[z['mesh_events'] for z in f],distance_to_Arest=[z['distance_to_Arest'] for z in f if 'distance_to_Arest' in z],first_rows_sha=digest([z['row_sha'] for z in f]))
  return outcounts
 read(x['A_pre_repair'],Aorig,'A_before');ar=x['A_repair']
 for rr in ar['rounds']:
  if 'read' in rr:
   w=W0.clone();cols=list(rr['columns']);w[:,cols]=torch.from_numpy(unpack(rr['candidate_columns_bytes']).copy());assert data_sha256(w)==rr['candidate_sha'];read(rr['read'],w,'A_repair_'+str(rr['round']))
 if 'B_rest_stock' in x:out['B_stock']=read(x['B_rest_stock']['read'],B,'B_stock')
 if 'B_rest_Astar' in x:out['B_Astar']=read(x['B_rest_Astar']['read'],A,'B_Astar')
 def arm(r,base,src,W,label):
  names=r['names'];paths=[('spiking_language_loop',k) for k in names];assert data_sha256(_masked(base,paths))==r['complement_sha'];applied=replace(base,{k:src[k] for k in names});assert data_sha256(applied)==r['applied_sha'] and data_sha256(base)==r['before_sha'];assert r['exact_nonselected'] and r['restored_exact'];assert all(r['selected_source_sha'][k]==data_sha256(src[k]) for k in names);return dict(names=names,nonselected_complement_exact=True,applied_owner_sha=r['applied_sha'],restored_exact=r['restored_exact'],native=read(r['native']['read'],W,label))
 for r in x.get('B_swaps',[]):out['B_swaps'].append(arm(r,baseB,ae,A,'B_swap_'+str(len(out['B_swaps']))))
 if 'A_requalified_baseline' in x:out['A_requalified_baseline']=read(x['A_requalified_baseline']['read'],A,'A_requalified')
 for r in x.get('A_swaps',[]):out['A_swaps'].append(arm(r,baseA,be,A,'A_swap_'+str(len(out['A_swaps']))))
 out.update(native_committed_ticks=ticks,speculative_ticks=0,speech_attempts=attempts,full_vocab_score_rows=len(scores),score_receipts_sha=digest(scores),held_attempts=0,physical_carrier=False);return out
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=audit(a.archive,a.prior);a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
