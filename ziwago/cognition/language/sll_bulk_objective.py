"""Exact vocabulary-normalized native SLL objective with bounded logit chunks.

Student logits are x @ (W0 + A@B). W0 is fixed native [516,V] projector;
A/B are optional external low-rank updates, materialized as ordinary native
weights after training. No extra inference head or runtime state is created.
Teacher support is optional conditional top-k distillation, explicitly not
full-distribution KL. All vocabulary columns enter exact log-sum-exp.
"""
from __future__ import annotations
import math
import torch


class _ChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,a,b,ids,masses,chunk):
        # Compute in fp32 for stable normalizers (source may be half precision).
        xf=x.float(); z=xf@a.float();n,v=xf.shape[0],w.shape[1]
        lse=torch.full((n,),-torch.inf,device=x.device);chosen=xf.new_zeros(n)
        for start in range(0,v,chunk):
            end=min(start+chunk,v);logits=xf@w[:,start:end].float()+z@b[:,start:end].float()
            lse=torch.logaddexp(lse,logits.logsumexp(-1))
            valid=(ids>=start)&(ids<end);local=(ids-start).clamp(0,end-start-1)
            chosen+=(logits.gather(1,local)*masses*valid).sum(1)
        ctx.save_for_backward(x,w,a,b,ids,masses,lse,z);ctx.chunk=chunk
        return (lse-chosen).mean()
    @staticmethod
    def backward(ctx,dout):
        x=ctx.saved_tensors[0]
        with torch.autocast(device_type=x.device.type,enabled=False):
            return _ChunkedCE._backward_fp32(ctx,dout)

    @staticmethod
    def _backward_fp32(ctx,dout):
        x,w,a,b,ids,masses,lse,z=ctx.saved_tensors;xf=x.float();af=a.float();n,v=xf.shape[0],w.shape[1]
        gx=torch.zeros_like(xf);ga=torch.zeros_like(af);gb=torch.empty_like(b);gw=torch.empty_like(w) if ctx.needs_input_grad[1] else None
        gz=torch.zeros_like(z)
        for start in range(0,v,ctx.chunk):
            end=min(start+ctx.chunk,v);wc=w[:,start:end].float();bc=b[:,start:end].float()
            logits=xf@wc+z@bc;prob=(logits-lse[:,None]).exp_()
            valid=(ids>=start)&(ids<end);local=(ids-start).clamp(0,end-start-1)
            prob.scatter_add_(1,local,-masses*valid);prob.mul_(dout.float()/n)
            gx.add_(prob@wc.T);gz.add_(prob@bc.T);gb[:,start:end]=(z.T@prob).to(b.dtype)
            if gw is not None:gw[:,start:end]=(xf.T@prob).to(w.dtype)
        gx.add_(gz@af.T);ga.copy_(xf.T@gz)
        return gx.to(x.dtype),gw,ga.to(a.dtype),gb,None,None,None


def exact_chunked_loss(features,base,targets,*,a=None,b=None,chunk=4096,teacher_ids=None,teacher_probs=None,teacher_weight=0.,validate_base=True):
    """Mean CE over valid rows, exact full-vocab normalization.

    Optional masses represent a normalized teacher distribution on listed IDs
    only. This is cross entropy to a mixed hard/conditional-soft target; no
    approximate denominator and no claims about probabilities outside top-k.
    Requires ordinary fp32 math; AMP disabled by caller or internally below.
    """
    if features.ndim!=2 or base.ndim!=2 or features.shape[1]!=base.shape[0] or targets.shape!=(len(features),) or targets.dtype!=torch.long or not len(features):raise ValueError('Invalid feature/weight/target shape')
    if not features.is_floating_point() or not base.is_floating_point() or not torch.isfinite(features).all() or (validate_base and not torch.isfinite(base).all()):raise ValueError('Invalid native feature or weight')
    if type(chunk) is not int or chunk<1 or not math.isfinite(teacher_weight) or not 0<=teacher_weight<=1:raise ValueError('Invalid objective configuration')
    if targets.device!=features.device or base.device!=features.device or bool(((targets<0)|(targets>=base.shape[1])).any()):raise ValueError('Invalid target/device')
    if a is None and b is None:a=features.new_zeros(features.shape[1],0);b=features.new_zeros(0,base.shape[1])
    if a is None or b is None or a.ndim!=2 or b.shape!=(a.shape[1],base.shape[1]) or a.shape[0]!=base.shape[0] or a.device!=base.device or b.device!=base.device or not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('Invalid low-rank update')
    ids=targets[:,None]; masses=torch.full_like(ids,1-teacher_weight,dtype=torch.float32)
    if teacher_weight:
        if teacher_ids is None or teacher_probs is None or teacher_ids.ndim!=2 or teacher_ids.shape[0]!=len(features) or teacher_ids.shape!=teacher_probs.shape or teacher_ids.dtype!=torch.long or teacher_ids.device!=features.device or teacher_probs.device!=features.device or not teacher_probs.is_floating_point() or not torch.isfinite(teacher_probs).all() or bool(((teacher_ids<0)|(teacher_ids>=base.shape[1])).any()) or bool((teacher_probs<0).any()) or not torch.allclose(teacher_probs.sum(1),torch.ones(len(features),device=features.device),atol=1e-5,rtol=1e-5):raise ValueError('Teacher support must contain normalized finite probabilities')
        sorted_ids=teacher_ids.sort(1).values
        if sorted_ids.shape[1]>1 and bool((sorted_ids[:,1:]==sorted_ids[:,:-1]).any()):raise ValueError('Duplicate teacher support IDs')
        ids=torch.cat((ids,teacher_ids),1);masses=torch.cat((masses,teacher_probs.float()*teacher_weight),1)
    with torch.autocast(device_type=features.device.type,enabled=False):
        return _ChunkedCE.apply(features,base,a,b,ids,masses,chunk)


class NativeLowRankSLL(torch.nn.Module):
    """Trainable external low-rank update on a fixed native vocabulary order."""
    def __init__(self,loop,rank=16,trainer_seed=42):
        super().__init__();source=loop.w_projector.detach()
        ids=list(loop.token_ids)
        if source.shape!=(516,50257) or len(ids)!=50257 or set(ids)!=set(range(50257)) or loop.token_to_col!={tid:i for i,tid in enumerate(ids)}:raise ValueError('Expected complete native 516×50257 GPT2 projector and exact existing token map')
        self.token_ids=ids
        self.register_buffer('id_to_col',torch.tensor([loop.token_to_col[i] for i in range(50257)],dtype=torch.long,device=source.device))
        if type(rank) is not int or not 1<=rank<=516:raise ValueError('Invalid low rank')
        if not source.is_floating_point() or not torch.isfinite(source).all():raise ValueError('Invalid native base')
        if type(trainer_seed) is not int:raise ValueError('Explicit trainer seed required')
        generator=torch.Generator(device=source.device).manual_seed(trainer_seed)
        self.register_buffer('base',source.clone());self.a=torch.nn.Parameter(torch.randn(516,rank,device=source.device,generator=generator)*.01);self.b=torch.nn.Parameter(torch.zeros(rank,50257,device=source.device));self.loop=loop
    def loss(self,features,targets,valid,**kwargs):
        if features.shape[:-1]!=targets.shape or targets.shape!=valid.shape or valid.dtype!=torch.bool:raise ValueError('Incorrect sequence masks')
        x=self.loop.decoder_input(features[valid]); y=targets[valid]
        if bool(((y<0)|(y>=50257)).any()):raise ValueError('Invalid native token target')
        y=self.id_to_col[y]
        for key in ('teacher_ids','teacher_probs'):
            if kwargs.get(key) is not None:kwargs[key]=kwargs[key][valid]
        if kwargs.get('teacher_ids') is not None:
            ids=kwargs['teacher_ids']
            if ids.dtype!=torch.long or bool(((ids<0)|(ids>=50257)).any()):raise ValueError('Invalid native teacher token IDs')
            kwargs['teacher_ids']=self.id_to_col[ids]
        return exact_chunked_loss(x,self.base,y,a=self.a,b=self.b,validate_base=False,**kwargs)
    @torch.no_grad()
    def candidate(self,chunk=4096,normalize=True):
        w=torch.empty_like(self.base)
        for start in range(0,w.shape[1],chunk):
            end=min(start+chunk,w.shape[1]);part=self.base[:,start:end].float()+self.a@self.b[:,start:end]
            if normalize:
                norms=part.norm(dim=0);part=part/norms.clamp_min(1e-12)
            w[:,start:end]=part.to(w.dtype)
        if not torch.isfinite(w).all():raise ValueError('Nonfinite candidate projector')
        return w


@torch.no_grad()
def score_full_vocab(features,weight,targets,chunk=4096):
    """Exact heldout CE and top-1 over all native tokens, no dense N×V tensor."""
    if not len(features):return {'positions':0,'mean_nll':None,'correct':0}
    x=features.float();lse=torch.full((len(x),),-torch.inf,device=x.device);best=lse.clone();winner=torch.zeros_like(targets);selected=torch.zeros_like(lse)
    for i in range(0,weight.shape[1],chunk):
        logits=x@weight[:,i:i+chunk].float();lse=torch.logaddexp(lse,logits.logsumexp(1))
        local=(targets-i).clamp(0,logits.shape[1]-1);inside=(targets>=i)&(targets<i+logits.shape[1]);selected+=logits.gather(1,local[:,None])[:,0]*inside
        value,index=logits.max(1);improved=value>best;best=torch.maximum(best,value);winner=torch.where(improved,index+i,winner)
    return {'positions':len(x),'mean_nll':float((lse-selected).mean()),'correct':int((winner==targets).sum())}


def fit_bulk_sll(loop,train_batches,heldout_batches,feature_provider,*,receiver_seed,receiver_state_fingerprint,tokenizer_sha256,
                 rank=16,lr=.003,chunk=4096,teacher_provider=None,teacher_weight=0.,max_steps=None,trainer_seed=42,
                 feature_provenance="unspecified external surrogate; live equivalence NOT established",corpus_identity=None):
    """External decoder-only fitting using frozen generic surrogate features.

    Callbacks receive input IDs + validity masks, never next-token targets.
    `feature_provider` must describe its provenance outside this function;
    native coordinates alone do not prove correspondence to live states.
    `teacher_provider` optionally returns [B,L,K] IDs and normalized probs.
    Caller owns document-disjoint iterators (use DocumentWindows). Candidate
    is native-shaped but not an installable slot without live compatibility.
    """
    import time,hashlib
    for label,value in [('receiver_state_fingerprint',receiver_state_fingerprint),('tokenizer_sha256',tokenizer_sha256)]:
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value):raise ValueError(f'Invalid {label}')
    if type(receiver_seed) is not int or lr<=0 or not math.isfinite(lr) or (max_steps is not None and (type(max_steps) is not int or max_steps<1)):raise ValueError('Invalid fixed-state training configuration')
    if teacher_weight and teacher_provider is None:raise ValueError('Teacher weight requires provider')
    if not isinstance(feature_provenance,str) or not feature_provenance.strip():raise ValueError('Explicit feature provenance required')
    if corpus_identity is not None and not isinstance(corpus_identity,dict):raise ValueError('Invalid caller-supplied corpus identity')
    model=NativeLowRankSLL(loop,rank,trainer_seed);device=model.base.device;opt=torch.optim.AdamW([model.a,model.b],lr=lr,weight_decay=0.)
    def materialize(batch):
        x,y,valid=batch;x=x.to(device);y=y.to(device);valid=valid.to(device)
        with torch.no_grad():features=feature_provider(x,valid)
        if features.shape!=(*x.shape,516) or features.device!=device:raise ValueError('Surrogate must provide native 516-D features on training device')
        return x,y,valid,features.detach()
    count=steps=0;loss_sum=0.;start=time.perf_counter()
    for batch in train_batches:
        x,y,valid,features=materialize(batch)
        teacher_ids=teacher_probs=None
        if teacher_provider is not None and teacher_weight:
            with torch.no_grad():teacher_ids,teacher_probs=teacher_provider(x,valid)
        opt.zero_grad(set_to_none=True);loss=model.loss(features,y,valid,chunk=chunk,teacher_ids=teacher_ids,teacher_probs=teacher_probs,teacher_weight=teacher_weight)
        loss.backward();torch.nn.utils.clip_grad_norm_([model.a,model.b],1.,error_if_nonfinite=True);opt.step()
        n=int(valid.sum());count+=n;steps+=1;loss_sum+=float(loss.detach())*n
        if max_steps is not None and steps>=max_steps:break
    if not steps:raise ValueError('No training batches')
    if device.type=='cuda':torch.cuda.synchronize(device)
    fit_seconds=time.perf_counter()-start;candidate=model.candidate(chunk=chunk,normalize=True)
    if not torch.equal(loop.w_projector,model.base) or list(loop.token_ids)!=model.token_ids or loop.token_to_col!={t:i for i,t in enumerate(model.token_ids)}:raise RuntimeError('Source projector or token mapping changed during external fit')
    def metrics(weight):return {'positions':0,'nll_sum':0.,'correct':0}
    before=metrics(model.base);after=metrics(candidate);eval_start=time.perf_counter()
    with torch.no_grad():
        for batch in heldout_batches:
            x,y,valid,f=materialize(batch);rows=loop.decoder_input(f[valid]);labels=model.id_to_col[y[valid]]
            for record,w in ((before,model.base),(after,candidate)):
                m=score_full_vocab(rows,w,labels,chunk);record['positions']+=m['positions'];record['correct']+=m['correct'];record['nll_sum']+=(m['mean_nll'] or 0.)*m['positions']
    for record in (before,after):
        if not record['positions']:raise ValueError('No heldout token positions')
        record['mean_nll']=record.pop('nll_sum')/record['positions']
    def digest(t):
        h=hashlib.sha256(str((tuple(t.shape),str(t.dtype))).encode());h.update(memoryview(t.detach().cpu().contiguous().view(torch.uint8).numpy()));return h.hexdigest()
    return {'format':'ziwago.external-sll-bulk-candidate.v1','slot_id':'decoder_sll','receiver_seed':receiver_seed,'receiver_state_fingerprint':receiver_state_fingerprint,'tokenizer_sha256':tokenizer_sha256,
            'source_projector_sha256':digest(model.base),'candidate_projector_sha256':digest(candidate),'candidate_projector':candidate.cpu(),
            'token_ids':model.token_ids,'learning_rule_id':'readout_low_rank_exact_full_vocab_ce_v1','live_refinement_mode':'chemistry_gain_only',
            'report':{'rank':rank,'trainer_seed':trainer_seed,'feature_provenance':feature_provenance,'corpus_identity':corpus_identity,
                      'receiver_fingerprint_scope':'caller-supplied identity; not independently verified by external trainer', 'vocab_size':50257,'features':516,'steps':steps,'training_positions':count,'mean_training_mixed_ce':loss_sum/count,'fit_seconds':fit_seconds,'tokens_per_second':count/fit_seconds,'heldout_seconds':time.perf_counter()-eval_start,
                      'teacher_weight':teacher_weight,'teacher_objective':'conditional top-k cross entropy' if teacher_weight else 'none','before':before,'after_native_unit_norm_candidate':after,
                      'status':'CANDIDATE_ONLY_LIVE_GATE_NOT_RUN','normalization':'candidate normalized before heldout evaluation; training logits use unnormalized rank update'}}
