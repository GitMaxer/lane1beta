"""Independent read-only FIT-only rank and receipt bounds for native Y454.
No held rows read for fitting, no new learning, no answer lookup.
"""
import argparse,json,math
from pathlib import Path
from hashlib import sha256
import numpy as np


def unpack(v):
 b=bytes.fromhex(v['data']);assert sha256(b).hexdigest()==v['sha']
 return np.frombuffer(b,dtype=v['dtype']).reshape(v['shape']).astype('f8')


def run(path,matrix_dir=None):
 x=json.loads(path.read_text());old=x['fit']['A_projector_old'];p=x['fit']['protected'];assert old['fit'] and p['fit'] and old['rollback_exact'] and p['rollback_exact']
 A=np.stack([unpack(r['x']) for r in old['rows'] if r['event'] and r['native_eventful']]);_,s,q=np.linalg.svd(A,full_matrices=False);rank=int(np.sum(s>s[0]*1.e-12));Q=q[:rank];out=[]
 matrices=None
 if matrix_dir is not None:
  ab=matrix_dir/(path.stem+'.AB_local.pt');pp=matrix_dir/(path.stem+'.P_local.pt')
  if ab.exists() and pp.exists():
   import torch
   from ziwago.organism.trainer_handoff import data_sha256
   torch.set_num_threads(1);m=torch.load(ab,weights_only=False,map_location='cpu');pm=torch.load(pp,weights_only=False,map_location='cpu')
   assert data_sha256(m['A'])==x['A_sha'] and data_sha256(m['B'])==x['B_sha'] and data_sha256(pm['P'])==pm['sha'] and pm['sha']==x.get('seal',{}).get('protected_sha',pm['sha']) and m['token_ids']==list(range(50257))
   matrices=(m['A'],pm['P'])
 for step in x['target_steps']:
  basis=A;rows=p['rows']
  if 'actual_prefix_token' in step:
   rows=x['fit']['target_content']['rows'];hits0=[r for r in rows if r['id']==x['cases'][1]['id'] and r['position']==0 and r['selected']==step['actual_prefix_token'] and r['event'] and r['native_eventful']]
   if len(hits0)!=1:raise ValueError('missing actual eventful correct FIT prefix')
   basis=np.vstack((A,unpack(hits0[0]['x'])))
  _,ss,qq=np.linalg.svd(basis,full_matrices=False);rr=int(np.sum(ss>ss[0]*1.e-12));QQ=qq[:rr]
  hits=[r for r in rows if r['x']['sha']==step['fit_row_sha']]
  if len(hits)!=1:
   # Later EOS step may use newly observed correct prefix and additional
   # protected rows. Do not silently use the first-step basis.
   out.append(dict(status='unavailable_exact_fit_row',row_sha=step['fit_row_sha']));continue
  r=hits[0];v=unpack(r['x']);z=v-(v@QQ.T)@QQ;zn=float(np.linalg.norm(z));deficit=max(0.,step['margin']-step['before']);tmin=None if zn==0 else deficit/zn
  rec=dict(row_sha=step['fit_row_sha'],target=step.get('teacher_token',step.get('target')),position=r['position'],eventful=r['event'],old_rank=rr,old_singular=list(map(float,ss)),actual_row_norm=float(np.linalg.norm(v)),null_norm=zn,native_null_norm=step['residual_norm'],baseline_margin=step['before'],required_margin=step['margin'],target_only_min_increment=tmin,all_column_necessary_lower_bound=None if zn==0 else deficit/(math.sqrt(2.)*zn),native_increment=step.get('delta_norm'),native_total=step.get('displacement_from_A'),native_cap=step['cap'],native_status=step['status'])
  # Approximate direction lower bound on total-from-A from three provided
  # norm receipts, valid for first target step after P. FP32 represented total
  # vs FP64 incremental norm makes this diagnostic, not exact certificate.
  if r['position']==0 and 'delta_norm' in step and step['delta_norm']>0 and 'displacement_from_A' in step:
   a=x['projection']['represented_norm'];b=step['delta_norm'];c=step['displacement_from_A'];dot=(c*c-a*a-b*b)/2
   rec['approx_total_min_target_direction_lower_bound']=max(0.,b+dot/b)
  if matrices is not None and r['position']==0:
   import torch
   from ziwago.organism.trainer_handoff import data_sha256
   if __package__:
    from .single_row_certificate import certificate,absolute_budget_certificate,absolute_full_budget_bound
   else:
    from single_row_certificate import certificate,absolute_budget_certificate,absolute_full_budget_bound
   A0,P=matrices;vt=torch.from_numpy(v.astype('f4'));native=vt@P;assert data_sha256(native)==r['scores_sha']
   target=step['teacher_token'];f=certificate(P.numpy(),basis,v,target,margin=step['margin'],guard=2e-6,max_norm=10.)
   ab=absolute_budget_certificate(P.numpy(),A0.numpy(),basis,v,target,margin=step['margin'],guard=2e-6,cap=step['cap'],old_tol=2e-6)
   rec['full_vocab_static']=dict(exact_native_scores_sha=r['scores_sha'],baseline_margin_fp64=f.baseline_margin,unrestricted_global_min_increment=f.global_min_norm,target_only_min_increment=f.target_only_min_norm,absolute_target_minimum_total=ab.minimum_total_norm,absolute_target_status=ab.status,absolute_global_bound=absolute_full_budget_bound(P.numpy(),A0.numpy(),basis,v,target,margin=step['margin'],cap=step['cap']))
  out.append(rec)
 direct=[];represented_direct=None
 if matrices is not None and x.get('direct_steps'):
  import torch
  from ziwago.organism.trainer_handoff import data_sha256
  if __package__:
   from .single_row_certificate import score_projection,absolute_full_budget_bound
  else:
   from single_row_certificate import score_projection,absolute_full_budget_bound
  A0,_=matrices;current=A0.clone();first_row=None
  for step in x['direct_steps']:
   stage='direct_A' if 'actual_prefix_token' not in step else 'direct_content';rows=x['fit'][stage]['rows'];hits=[r for r in rows if r['x']['sha']==step['fit_row_sha']]
   if len(hits)!=1:raise ValueError('missing exact direct FIT row')
   r=hits[0];v=unpack(r['x']);basis=A if stage=='direct_A' else np.vstack((A,first_row));_,ss,qq=np.linalg.svd(basis,full_matrices=False);rr=int(np.sum(ss>ss[0]*1.e-12));QQ=qq[:rr];z=v-(v@QQ.T)@QQ;zn=float(np.linalg.norm(z));vt=torch.from_numpy(v.astype('f4'));native=vt@current;assert data_sha256(native)==r['scores_sha'];target=step['target']
   static=absolute_full_budget_bound(current.numpy(),A0.numpy(),basis,v,target,margin=step['margin'],cap=step['cap'])
   ds=score_projection(native.numpy(),target,step['margin']+2e-6);nominal=float(np.linalg.norm(ds)/zn) if zn else None
   rec=dict(stage=stage,row_sha=step['fit_row_sha'],native_scores_sha=r['scores_sha'],actual_rank=rr,null_norm=zn,native_null_norm=step['residual_norm'],global_static_total_bound=static,native_guard_min_increment=nominal,native_receipt_increment=step.get('delta_norm'),native_receipt_total=step.get('displacement_from_A'),native_status=step['status'])
   if stage=='direct_A':
    firsts=[r0 for r0 in x['fit'].get('direct_content',{}).get('rows',[]) if r0['id']==x['cases'][1]['id'] and r0['position']==0 and r0['selected']==target]
    first_row=unpack(firsts[0]['x']) if len(firsts)==1 else None
   cols=np.flatnonzero(ds!=0)
   if 'active_columns' in step:
    assert cols.tolist()==step['active_columns'];np.testing.assert_allclose(ds[cols],step['score_delta'],rtol=0,atol=1.e-12)
    if step['status']=='admitted_fit_candidate':
     # Independent reconstruction of the native code's actual new candidate
     # from its recorded score steps; local clone only. SVD multiplication
     # rounding may differ at <1e-16; actual represented equality verified.
     zd=torch.from_numpy(z.copy());coeff=torch.from_numpy(ds[cols].copy())/(zn*zn);current[:,cols]=(current[:,cols].double()+zd[:,None]*coeff[None,:]).float()
   direct.append(rec)
  dp=matrix_dir/(path.stem+'.D_local.pt')
  if dp.exists() and x.get('seal',{}).get('direct_sha'):
   m=torch.load(dp,weights_only=False,map_location='cpu');D=m['D'];assert data_sha256(D)==m['sha']==x['seal']['direct_sha']
   old_scoresA=[];old_scoresD=[];direct_fit=[]
   for r0 in old['rows']:
    vt=torch.from_numpy(unpack(r0['x']).astype('f4'));sa=vt@A0;sd=vt@D;assert data_sha256(sa)==r0['scores_sha'];old_scoresA.append(sa);old_scoresD.append(sd)
   dif=torch.stack(old_scoresD).double()-torch.stack(old_scoresA).double();old_drift=float(dif.abs().max())
   fit=x['fit'].get('direct_eos',x['fit'].get('direct_content'))
   for row0 in fit['rows']:
    vt=torch.from_numpy(unpack(row0['x']).astype('f4'));sd=vt@D;assert data_sha256(sd)==row0['scores_sha'];tok=row0['selected'];s=sd.clone();s[tok]=-torch.inf
    direct_fit.append(dict(source=row0['id'],position=row0['position'],selected=tok,margin=float(sd[tok]-s.max()),hard_competitor=int(s.argmax()),eventful=row0['event']))
   norm2=0.;changed=[]
   for i in range(0,D.shape[1],2048):
    dv=D[:,i:i+2048];av=A0[:,i:i+2048];delta=dv.double()-av.double();norm2+=float((delta*delta).sum());changed.extend((torch.flatnonzero((dv!=av).any(0))+i).tolist() if hasattr(torch,'flatnonzero') else (torch.nonzero((dv!=av).any(0)).ravel()+i).tolist())
   represented_direct=dict(exact_reconstructed_projector=bool(torch.equal(current,D)),old_full_vocab_max_drift=old_drift,old_full_vocab_rms_drift=float((dif*dif).mean().sqrt()),old_winners_A=[int(x.argmax()) for x in old_scoresA],old_winners_D=[int(x.argmax()) for x in old_scoresD],changed_columns=changed,total_displacement=math.sqrt(norm2),fit_actual_full_vocab=direct_fit)
 if matrices is None and x.get('direct_steps'):
  for step in x['direct_steps']:
   stage='direct_A' if 'actual_prefix_token' not in step else 'direct_content'
   if stage!='direct_A':
    direct.append(dict(stage=stage,status='receipt_only_later_stage_not_reconstructed'));continue
   hits=[r for r in x['fit'][stage]['rows'] if r['x']['sha']==step['fit_row_sha']]
   if len(hits)!=1:raise ValueError('missing direct FIT row')
   v=unpack(hits[0]['x']);z=v-(v@Q.T)@Q;zn=float(np.linalg.norm(z));deficit=max(0.,step['margin']-step['before']);ds=np.asarray(step.get('score_delta',[]),dtype='f8');lower=None if not zn else deficit/(math.sqrt(2.)*zn)
   direct.append(dict(stage=stage,row_sha=step['fit_row_sha'],actual_rank=rank,null_norm=zn,native_null_norm=step['residual_norm'],baseline_margin=step['before'],necessary_global_single_competitor_min_total=lower,global_budget_impossible=lower is not None and lower>step['cap'],native_score_delta_norm_over_z=float(np.linalg.norm(ds)/zn) if len(ds) and zn else None,native_receipt_increment=step.get('delta_norm'),native_receipt_total=step.get('displacement_from_A'),native_status=step['status'],scope='actual FIT rank + native raw margin/score-delta receipt; full score vector unavailable'))
 return dict(seed=x['seed'],status=x['status'],archive_sha=sha256(path.read_bytes()).hexdigest(),scope='FIT-only rank from exact actual packed rows; native margin/norm receipt cross-check; exact local matrix verification where available; approximate receipt-only total bound otherwise',old_rank=rank,rows=out,direct=direct,represented_direct=represented_direct)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--matrix-dir',type=Path);p.add_argument('inputs',type=Path,nargs='+');a=p.parse_args();rows=[run(f,a.matrix_dir) for f in a.inputs];a.out.write_text(json.dumps(rows,indent=2,allow_nan=False));print(json.dumps(rows,indent=2))
