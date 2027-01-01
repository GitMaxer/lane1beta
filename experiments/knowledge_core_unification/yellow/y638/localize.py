"""Read-only actual A*-rest vs B-rest lexical first-frame localization.
No native owner, writes, synthetic features, or per-row weight publication."""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from ziwago.organism.trainer_handoff import data_sha256

def first(r):return {z['id']:z for z in r['rows'] if z['position']==0}
def transport(doc,r):
 a,b=r['transport_span'];tr=doc['transport'][a:b];ids=[v['case_id'] for v in r['report']['rows']];assert len(tr)==len(ids);return dict(zip(ids,tr,strict=True))
def vec(p):return unpack(p).reshape(-1).astype('f8')
def norm(x):return float(np.linalg.norm(x))
def geom(a,b):
 x=np.asarray(a,'f8');y=np.asarray(b,'f8');nx=norm(x);ny=norm(y);return dict(l2=norm(x-y),norm_A=nx,norm_B=ny,cosine=float(x@y/(nx*ny)) if min(nx,ny)>0 else None,byte_exact=np.array_equal(x,y))
def span(X,Y):
 u,s,v=np.linalg.svd(X,full_matrices=False);tol=max(X.shape)*np.finfo(float).eps*s[0] if len(s) else 0;rank=int((s>tol).sum());Q=v[:rank];return dict(rank=rank,singular_values=s.tolist(),tol=float(tol),residual_fraction=[norm(y-(y@Q.T)@Q)/norm(y) if norm(y)>0 else None for y in Y])
def score(W,r,target):
 xx=torch.from_numpy(unpack(r['x']).copy());s=xx@W;own=float(s[target]);s2=s.clone();s2[target]=-torch.inf;return s,dict(winner_is_shared=int(s.argmax())==target,shared_margin=own-float(s2.max()),shared_score=own,top_score=float(s.max()),full_score_sha=data_sha256(s))
def run(path):
 raw=path.read_bytes();x=json.loads(raw);p=torch.load(path.with_suffix('.weights_local.pt'),weights_only=False,map_location='cpu');W0,Aorig,A,B=p['W0'],p['Aorig'],p['A'],p['B'];assert data_sha256(A)==x['corrected_A_sha']==x['A_repair']['seal']['C_sha'];assert data_sha256(B)==p['B_sha'];assert x['status']=='lexical_base_refused' and x['base_refused']=='actual_old_full_prefix_or_new_first_refusal';assert x['B_restored_exact'] and x['extension']['old_code_exact'] and x['extension']['old_latent_exact'] and x['extension']['fixed_context_bytes_exact'] and x['B_bridge']['old_factor_bytes_exact'];target=x['target_token_ids'][0][0];assert target==x['target_token_ids'][1][0]
 ar=x['A_original_baseline'];br=x['fit']['B_prior'];bs=x['fit']['B_stock'];fa,fb,fc=first(ar),first(br),first(bs);ta,tb,tc=transport(x,ar),transport(x,br),transport(x,bs);old=list(fa);assert len(old)==2 and len(fb)==len(fc)==4
 evidence=np.stack([vec(v['x']) for v in x['A_repair']['evidence']]);av=np.stack([vec(fa[k]['x']) for k in old]);bv=np.stack([vec(fb[k]['x']) for k in old]);duv=np.stack([vec(fc[k]['x']) for k in old]);evspan=span(evidence,bv);a_ev=span(evidence,av);changed=torch.count_nonzero(torch.any(A!=W0,dim=0)).item();changed_cols=torch.any(A!=W0,dim=0);row=[];scores=0;score_receipts=[]
 for k in old:
  a,b,c=fa[k],fb[k],fc[k];assert a['native_eventful'] and b['native_eventful'] and c['native_eventful'];g=geom(vec(a['x']),vec(b['x']));assert g['l2']>0
  a_score,qa=score(A,a,target);b_score,qb=score(A,b,target);c_score,qc=score(B,c,target);assert qa['full_score_sha']==a['scores_sha'] and qb['full_score_sha']==b['scores_sha'] and qc['full_score_sha']==c['scores_sha'];scores+=3;score_receipts.extend([(k,'Astar_rest_Astar',qa['full_score_sha']),(k,'Brest_Astar',qb['full_score_sha']),(k,'Brest_Bstar',qc['full_score_sha'])]);qa.pop('full_score_sha');qb.pop('full_score_sha');qc.pop('full_score_sha')
  old_w0,wa=score(W0,a,target);new_w0,wb=score(W0,b,target);det_B_old,ba=score(B,a,target);det_B_Brest,bb=score(B,b,target)
  # Counterfactual scores above are plain archived-row matrix readouts, never native predictions.
  a0=ta[k];b0=tb[k];c0=tc[k];assert a0['source_pin']==b0['source_pin'] and a0['lexical_sha']==b0['lexical_sha'] and a0['partition_sha']==b0['partition_sha'] and b0['source_pin']==c0['source_pin'];r=dict(feature=g,feature_pattern_block=geom(vec(a['x'])[:512],vec(b['x'])[:512]),feature_rate_block=geom(vec(a['x'])[512:],vec(b['x'])[512:]),B_rest_first_row_same_Astar_Bstar=a['x']['sha']!=b['x']['sha'] and b['x']['sha']==c['x']['sha'],B_rest_Astar_Bstar_feature=geom(vec(b['x']),vec(c['x'])),CA3_stock_pole=geom(vec(a0['stock_pole']),vec(b0['stock_pole'])),typed_mixed_pole=geom(vec(a0['mixed']),vec(b0['mixed'])),same_context_sha=a0['context_sha']==b0['context_sha'],same_native_poles=a0['native_poles']==b0['native_poles'],same_B_rest_typed_mixed=b0['mixed']['sha']==c0['mixed']['sha'],same_source_pin=True,same_lexical_sha=True,mesh_events_Astar_rest=a['mesh_events'],mesh_events_Brest_Astar=b['mesh_events'],mesh_events_Brest_Bstar=c['mesh_events'],actual_scores=dict(Astar_rest_Astar=qa,Brest_Astar=qb,Brest_Bstar=qc),same_projector_score_delta_rms=float((a_score-b_score).double().square().mean().sqrt()),same_projector_score_delta_max=float((a_score-b_score).abs().max()),Astar_Brest_winner_changed_from_W0_column=bool(changed_cols[b_score.argmax()]),detached_W0_shared_margin_Arest=wa['shared_margin'],detached_W0_shared_margin_Brest=wb['shared_margin'],detached_Bstar_on_Arest_shared_margin=ba['shared_margin'],detached_Bstar_on_Brest_Astar_row_shared_margin=bb['shared_margin']);row.append(r)
 # Both new first rows at identical B state also checked; no target answers injected.
 for k in fb:
  if k in old:continue
  for W,z in ((A,fb[k]),(B,fc[k])):
   _,s=score(W,z,target);assert s['full_score_sha']==z['scores_sha'];scores+=1;score_receipts.append((k,'Brest_new',s['full_score_sha']))
 result=dict(scope='read-only archived actual matched first decoder rows; no native, no held, no answer injection; aggregate geometry/scores SHA only',seed=x['seed'],prior_raw_sha=sha256(raw).hexdigest(),actual_full_vocab_score_rows=scores,score_receipts_sha=sha256(json.dumps(score_receipts,separators=(',',':'),allow_nan=False).encode()).hexdigest(),matched_old_cases=2,first_rows_Arest_geometry=span(av,av),first_rows_Brest_geometry=span(bv,bv),Brest_residual_to_Arest_first_span=span(av,bv),A_repair_evidence_span_at_Arest=a_ev,A_repair_evidence_span_at_Brest=evspan,Astar_changed_W0_column_count=changed,actual_old_case_geometry=row,all_Brest_first_rows_Astar_Bstar_byte_exact=all(fb[k]['x']['sha']==fc[k]['x']['sha'] for k in fb),all_old_source_h_chart_retained=True,VSA_encoder_pin_A_B_exact=x['training'][0]['encoder_pin']==x['training'][1]['encoder_pin'],Astar_rest_owner_sha=x['A_corrected_rest_sha'],Brest_owner_sha=x['B_rest_sha'],Astar_original_clock=x['A_repair']['original_A_clock'],B_training_ticks=x['training'][1]['ticks'],Astar_Brest_exact_projector=True,other_nonprojector_SLL_matrix_pins_available=False,physiology_snapshot_pins_available=False,qualifier='post-decoder-row shift can be measured, but archived raw evidence cannot uniquely assign it to learned SLL encoder vs native physiology; no matrix restoration with missing exact checkpoints')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);r=run(a.archive);a.out.write_text(json.dumps(r,indent=2,allow_nan=False))
