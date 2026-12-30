"""Local phase/context projection before actual native rank-one W write.
Source-only actual onset witnesses, never held-out queries or teacher answer
in address/geometry. Bounded full-vocab waterfill, stock pending credit and
norm budget unchanged, explicit EOS-vs-content phase. Matched-direction sham
uses the same coefficient rule and budget on its own recorded prestate;
realized norms across diverging trajectories need not be equal.
"""
from __future__ import annotations
from contextlib import contextmanager
import torch
import base64,zlib
from joint_source_waterfill import joint_source_waterfill
from ziwago.cortex import spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256
from local_margin_credit import waterfill,gaps,guarded_scale
from sparse_guarded_fp64 import sparse_guarded_scale_fp64,rounded_full_vocabulary_ok

@torch.no_grad()
def orthogonal_direction(x,witnesses):
    z=x.double();norm=float(z.norm());require=torch.isfinite(z).all()
    if z.ndim!=1 or not bool(require)or norm<=0:raise ValueError('invalid native direction')
    if witnesses.ndim!=2 or witnesses.shape[1]!=len(z)or not bool(torch.isfinite(witnesses).all()):raise ValueError('invalid current physical witness span')
    if not len(witnesses):return z/norm,dict(rank=0,residual_norm=norm,effective_norm=norm,residual_ratio=1.,excluded=False)
    Q,S,V=torch.linalg.svd(witnesses.double(),full_matrices=False);rank=int((S>max(float(S[0])*1e-7,1e-12)).sum())if len(S)else 0
    basis=V[:rank];residual=z-basis.T@(basis@z);rnorm=float(residual.norm());ratio=rnorm/norm
    if ratio<=1e-6:return None,dict(rank=rank,residual_norm=rnorm,effective_norm=0.,residual_ratio=ratio,excluded=True)
    d=residual/rnorm;effective=float(torch.dot(z,d))
    if effective<=1e-10 or not bool(torch.isfinite(d).all()):raise ValueError('nonpositive native projected support')
    return d,dict(rank=rank,residual_norm=rnorm,effective_norm=effective,residual_ratio=ratio,excluded=False)

class PhaseCredit:
    def __init__(self,mode):
        if mode not in ('phase_projected','phase_sham','phase_balanced','phase_joint','phase_balanced_guarded'):raise ValueError('projection mode')
        self.mode=mode;self.receipts=[];self.onsets=[];self.context=None;self.old_history=[]
    @contextmanager
    def scope(self,loop,eos_id):
        if loop.projector_optimizer!='sgd'or loop.projector_weight_decay!=0. or not loop.projector_updates_enabled:raise ValueError('requires native SGD without decay')
        ids=tuple(loop.token_ids);eos=loop.token_to_col[eos_id];old_learn=sl.SpikingLanguageLoop.learn;old_update=sl._update_projector;active=None;mark=len(self.receipts)
        def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
            nonlocal active
            if owner is not loop or active is not None:raise RuntimeError('foreign or nested native credit')
            pending=sl._PREDICTIONS.get(owner)
            if pending is None or pending[0] is not out or tuple(owner.token_ids)!=ids:raise RuntimeError('missing actual pending source event')
            active=dict(target=int(target_token),ticks=[f.tick_id for f in out.zone_event_frames],scores=pending[2].detach().clone(),calls=0)
            try:
                result=old_learn(owner,out,target_token,token_ids,task_modulation,modulators)
                if active['calls']!=int(bool(result.get('updated'))):raise RuntimeError('native update count discrepancy')
                self.receipts.append(dict(target=active['target'],ticks=active['ticks'],native_updated=bool(result.get('updated')),loss_status=result.get('loss_status'),local=active.get('local'),native=result));return result
            finally:active=None
        @torch.no_grad()
        def update(weights,features,error,gain,**kwargs):
            if active is None or active['calls']or weights is not loop.w_projector or tuple(loop.token_ids)!=ids:raise RuntimeError('not actual local projector write')
            if kwargs.get('optimizer','sgd')!='sgd'or kwargs.get('weight_decay',0.)!=0.:raise RuntimeError('unsupported optimizer')
            x=features.detach().to(weights);scores=x@weights
            if not torch.allclose(scores,active['scores'].to(scores),atol=2e-6,rtol=2e-6):raise RuntimeError('native score reconstruction')
            active['calls']+=1;y=loop.token_to_col[active['target']];norm=float(x.double().norm());budget=float(gain)*norm*float(error.double().norm());old_margin=float(gaps(scores[None,:],torch.tensor([y],device=scores.device))[0]);eos_gap=float(scores[eos]-scores[y])if y!=eos else old_margin
            phase='stop'if y==eos else'content';selected=[r for r in self.onsets if phase=='stop'or r['context']!=self.context]
            span=torch.stack([r['feature']for r in selected]).to(x)if selected else torch.empty((0,x.numel()),dtype=x.dtype,device=x.device)
            d,cert=orthogonal_direction(x,span)
            if self.mode in ('phase_balanced','phase_joint','phase_balanced_guarded') and phase=='content':
                same=[r for r in self.onsets if r['context']==self.context]
                cert['balanced_content']=True
                if d is not None and len(same)==1:
                    live=same[0]['feature'].to(x);b,same_cert=orthogonal_direction(live,span)
                    if b is not None and float((d+b).norm())>1e-6:
                        candidate=(d+b)/(d+b).norm();t=float(x.double()@candidate);q=float(live.double()@candidate)
                        if t>1e-10 and q>1e-10:
                            cert.update(projected_teacher_support=cert['effective_norm'],projected_live_support=float(live.double()@d),balanced_live_support=q,balanced_source=same[0]['source'],balanced_feature_sha=same[0]['feature_sha'],effective_norm=t)
                            d=candidate
                        else:d=None
                    else:d=None
                else:d=None
                if d is None:cert.update(excluded=True,effective_norm=0.)
            joint=self.mode=='phase_joint' and phase=='content'
            joint_before=None;raw_receipt=None
            guard=self.mode=='phase_balanced_guarded'
            if guard:
                hx=torch.stack([r[0]for r in self.old_history]).to(x)if self.old_history else torch.empty((0,x.numel()),dtype=x.dtype,device=x.device)
                labels=torch.tensor([r[1]for r in self.old_history],dtype=torch.int64,device=x.device)
                hs=hx@weights;old_gaps=gaps(hs,labels);positive=old_gaps>0
                cert.update(old_guard=True,old_rows=len(labels),old_positive=int(positive.sum()),old_pre_scores_sha=data_sha256(hs.cpu()),old_pre_gaps=old_gaps.tolist(),old_label_cols=labels.tolist(),old_alpha=0. if d is None else 1.,old_dense_shadow=False)
                floors=torch.minimum(old_gaps,torch.full_like(old_gaps,.05))

            if joint:
                cert['joint_content']=True
                if d is not None:
                    live_scores=live@weights
                    live_sha=data_sha256(live_scores.cpu())
                    cert.update(joint_live_score_sha=live_sha,joint_witness_score_sha=same[0].get('score_sha'))
                    if live_sha!=same[0].get('score_sha'):
                        d=None;cert.update(excluded=True,effective_norm=0.,joint_refusal='current free source score mismatch')
                    else:
                        joint_before=torch.stack((scores,live_scores))
                        cert['joint_live_pre_margin']=float(gaps(live_scores[None,:],torch.tensor([y],device=scores.device))[0])
                else:cert['joint_refusal']='unavailable balanced residual'
            cert.update(stock_budget=budget,phase=phase,source_context=self.context,witness_count=len(selected),witnesses=[dict(source=r['source'],feature_sha=r['feature_sha'],context=r['context'])for r in selected]);requested=applied=move=0.;changed=0;rejected=False
            if d is not None:
                if joint:
                    h,wf=joint_source_waterfill(joint_before,y,[cert['effective_norm'],cert['balanced_live_support']],budget)
                else:h,wf=waterfill(scores,y,cert['effective_norm'],budget)
                cert.update(wf);direction=d if self.mode!='phase_sham'else x.double()/norm
                if guard:
                    proj=hx.double()@direction
                    alpha,floors,positive=sparse_guarded_scale_fp64(hs,labels,proj,h)
                    ad,fd,pd=guarded_scale(hs,labels,proj,h)
                    if alpha!=ad or not torch.equal(floors,fd)or not torch.equal(positive,pd):raise RuntimeError('shared strict FP64 vs original dense guard mismatch')
                    cert.update(old_alpha=alpha,old_dense_shadow=True,old_pre_guard_norm=float(h.norm()),old_floors=floors.tolist())
                    h*=alpha
                cols=torch.where(h!=0)[0];old=weights[:,cols].clone();before=span@weights if len(span)else None
                if len(cols):
                    proposal=(old.double()+direction[:,None]*h[cols][None,:]).to(weights);weights[:,cols]=proposal;applied=float((proposal-old).double().norm());requested=float(h.norm());move=float((span@weights-before).abs().max())if before is not None else 0.
                    joint_adverse=False
                    if joint:
                        actual_rows=torch.stack((x@weights,live@weights))
                        actual_gaps=gaps(actual_rows,torch.tensor([y,y],device=scores.device))
                        joint_adverse=any(float(q)<v-4e-6 for q,v in zip(actual_gaps,wf['pre_margins']))
                    old_adverse=guard and not rounded_full_vocabulary_ok(hx@weights,labels,floors,positive,applied,budget)
                    if applied>budget+2e-6 or(self.mode!='phase_sham'and move>4e-6)or joint_adverse or old_adverse:weights[:,cols]=old;applied=0.;rejected=True
                    changed=int((weights[:,cols]!=old).any(dim=0).sum())
                if rejected:move=float((span@weights-before).abs().max())if before is not None else 0.
            after=x@weights
            if joint_before is not None:
                live_after=live@weights
                actual_rows=torch.stack((after,live_after))
                cert.update(joint_live_post_margin=float(gaps(live_after[None,:],torch.tensor([y],device=scores.device))[0]),
                            joint_live_post_sha=data_sha256(live_after.cpu()))
                def encode(v):
                    if v.dtype!=torch.float32:raise RuntimeError('joint raw receipt requires native float32')
                    return base64.b64encode(zlib.compress(v.detach().cpu().contiguous().numpy().tobytes(),6)).decode('ascii')
                raw_receipt=dict(pre=encode(joint_before),post=encode(actual_rows),shape=list(joint_before.shape),dtype='float32-le-zlib-base64',
                                 coefficients=[[int(i),float(h[i])]for i in torch.where(h!=0)[0]] if d is not None else [])
            if guard:
                hp=hx@weights;post_gaps=gaps(hp,labels)
                cert.update(old_positive_retained=int((positive&(post_gaps>0)).sum()),old_post_gaps=post_gaps.tolist(),old_post_scores_sha=data_sha256(hp.cpu()),old_rounded_ok=rounded_full_vocabulary_ok(hp,labels,floors,positive,applied,budget))
                if not cert['old_rounded_ok']:raise RuntimeError('final shared FP64 guard receipt rejected')
            cert.update(actual_norm=applied,rounded_rejected=rejected,protected_score_move=move)
            active['local']=dict(feature=x.cpu().tolist(),feature_sha=data_sha256(x.cpu()),target=active['target'],target_col=y,eos_col=eos,gain=float(gain),pre_score_sha=data_sha256(scores.cpu()),post_score_sha=data_sha256(after.cpu()),pre_margin=old_margin,post_margin=float(gaps(after[None,:],torch.tensor([y],device=after.device))[0]),pre_role_gap=eos_gap,post_role_gap=float(after[eos]-after[y])if y!=eos else float(gaps(after[None,:],torch.tensor([y],device=after.device))[0]),requested_norm=requested,applied_norm=applied,changed_columns=changed,certificate=cert)
            if raw_receipt is not None:active['local']['joint_raw']=raw_receipt
            return requested,applied
        sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
        try:yield
        except BaseException:del self.receipts[mark:];raise
        finally:sl.SpikingLanguageLoop.learn=old_learn;sl._update_projector=old_update
