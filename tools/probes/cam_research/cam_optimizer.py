"""Matched external low-rank SLL optimizer controls on frozen observations.

Uses the existing chunked native-coordinate objective. This is not a native
learning rule or an installable slot; no receiver or target enters inference.
"""
from __future__ import annotations

import hashlib
import math
import time
from typing import Mapping


def compare_sll_optimizers(base, train_features, train_columns, dev_features, dev_columns, *,
                           train_families, dev_families, mutable_columns, source_anchor: str,
                           rank=8, steps=8, batch_size=32, chunk=4096, seed=42,
                           learning_rates: Mapping[str,float] | None=None, target_nll=None):
    import torch
    from ziwago.cognition.language.sll_bulk_objective import exact_chunked_loss, score_full_vocab
    if not isinstance(source_anchor,str) or len(source_anchor)!=64 or any(c not in '0123456789abcdef' for c in source_anchor):
        raise ValueError('Explicit exact source anchor required')
    if not torch.is_tensor(base) or base.dtype!=torch.float32 or base.ndim!=2 or min(base.shape)<2 or not bool(torch.isfinite(base).all()):
        raise ValueError('Finite FP32 native-coordinate projector required')
    d,v=base.shape;dev=base.device
    if type(rank) is not int or not 1<=rank<=min(d,v) or any(type(n) is not int or not 1<=n<=100000 for n in (steps,batch_size,chunk)) or type(seed) is not int or not 0<=seed<2**63:
        raise ValueError('Invalid bounded fit budget')
    def verify_rows(x,y,f):
        if (not torch.is_tensor(x) or x.device!=dev or x.dtype!=torch.float32 or x.ndim!=2 or x.shape[1]!=d or not len(x)
                or not bool(torch.isfinite(x).all()) or not torch.is_tensor(y) or y.shape!=(len(x),) or y.device!=dev
                or y.dtype!=torch.long or bool(((y<0)|(y>=v)).any())):
            raise ValueError('Require finite frozen decoder inputs and native column labels')
        if not isinstance(f,(tuple,list)) or len(f)!=len(x) or any(not isinstance(i,str) or not i.strip() for i in f):
            raise ValueError('Independent semantic family per observation required')
        return x.detach(),y.detach(),tuple(f)
    x,y,f=verify_rows(train_features,train_columns,train_families);u,z,g=verify_rows(dev_features,dev_columns,dev_families)
    if set(f)&set(g):raise ValueError('Train/dev family overlap')
    if not torch.is_tensor(mutable_columns) or mutable_columns.device!=dev or mutable_columns.dtype!=torch.bool or mutable_columns.shape!=(v,) or not bool(mutable_columns.any()):
        raise ValueError('Require explicit nonempty native mutable column mask')
    if target_nll is not None and (type(target_nll) not in (int,float) or not math.isfinite(target_nll) or target_nll<0):raise ValueError('Invalid dev quality target')
    # No hidden zero-column activation and no changed immutable byte.
    mutable=mutable_columns.detach() & (base.detach().abs().amax(0)>0)
    if not bool(mutable.any()):raise ValueError('No already-active mutable native columns')
    lrs=dict({'adamw':.003,'sgd':.03,'rmsprop':.003,'muon':.003} if learning_rates is None else learning_rates)
    if not lrs or any(k not in ('adamw','sgd','rmsprop','muon') or type(a) not in (int,float) or not math.isfinite(a) or a<=0 for k,a in lrs.items()):raise ValueError('Explicit finite optimizer LRs required')
    # Cap arithmetic and workspace; this is a bounded comparative pilot.
    if (steps*min(batch_size,len(x))*d*v*len(lrs)>100_000_000_000 or d*v*4>256*1024**2
            or (d+v)*rank*4>128*1024**2 or len(u)*d*v*len(lrs)>20_000_000_000):raise ValueError('Requested optimizer experiment exceeds bounded CPU/accelerator work')
    def sync():
        if dev.type=='cuda':torch.cuda.synchronize(dev)
    # Pin original bytes without writing or touching global Torch RNG.
    def digest(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    pinned=digest(base);base=base.detach();base_metrics=score_full_vocab(u,base,z,chunk)
    r=torch.Generator(device=dev).manual_seed(seed)
    a0=torch.randn((d,rank),generator=r,device=dev,dtype=torch.float32)*.01
    orders=[torch.randperm(len(x),generator=r,device=dev)[:min(batch_size,len(x))] for _ in range(steps)]
    reports={}
    for key,lr in lrs.items():
        if key=='muon' and not hasattr(torch.optim,'Muon'):
            reports[key]={'status':'unavailable_in_installed_torch','lr':lr};continue
        A=torch.nn.Parameter(a0.clone());B=torch.nn.Parameter(torch.zeros((rank,v),device=dev,dtype=torch.float32))
        params=[A,B]
        if key=='adamw':opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
        elif key=='sgd':opt=torch.optim.SGD(params,lr=lr)
        elif key=='rmsprop':opt=torch.optim.RMSprop(params,lr=lr)
        else:opt=torch.optim.Muon(params,lr=lr,weight_decay=0.)
        sync();started=time.perf_counter();fit_seconds=0.;curve=[];first=None
        # All arms get the same examples, same seed, full-vocab exact CE.
        for step,ids in enumerate(orders,1):
            sync();t=time.perf_counter();opt.zero_grad(set_to_none=True)
            loss=exact_chunked_loss(x[ids],base,y[ids],a=A,b=B*mutable,chunk=chunk)
            loss.backward();torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
            with torch.no_grad():B[:,~mutable]=0.
            sync();fit_seconds+=time.perf_counter()-t
            # Materialize final unit-normalized mutable columns only.
            with torch.no_grad():
                w=base.clone()
                for lo in range(0,v,chunk):
                    hi=min(v,lo+chunk);active=mutable[lo:hi]
                    proposed=base[:,lo:hi]+A@B[:,lo:hi]
                    norms=proposed.norm(dim=0)
                    if not bool(torch.isfinite(proposed).all()) or bool((active&(norms<=0)).any()):raise ValueError('Invalid native-coordinate candidate')
                    if bool(active.any()):w[:,lo:hi][:,active]=proposed[:,active]/norms[active]
                if not torch.equal(w[:,~mutable].contiguous().view(torch.uint8),base[:,~mutable].contiguous().view(torch.uint8)):raise RuntimeError('Immutable column changed')
                metric=score_full_vocab(u,w,z,chunk)
            sync();elapsed=time.perf_counter()-started
            curve.append({'step':step,'train_loss':float(loss.detach()),'dev_nll':metric['mean_nll'],'dev_correct':metric['correct'],'wall_seconds':elapsed})
            if target_nll is not None and first is None and metric['mean_nll']<=target_nll:first={'step':step,'wall_seconds':elapsed}
        reports[key]={'status':'detached_fit_not_accepted','lr':lr,'steps':steps,'rank':rank,'curve':curve,
                      'fit_seconds':fit_seconds,'first_dev_quality_target':first,'candidate_sha256':digest(w)}
    if digest(base)!=pinned:raise RuntimeError('Source projector changed during detached optimization')
    return {'status':'OPTIMIZER_DIAGNOSTIC_NOT_ACCEPTED','source_anchor':source_anchor,'source_projection_sha256':pinned,
            'source_restored':True,'train_families':len(set(f)),'dev_families':len(set(g)),
            'train_positions_per_arm':sum(len(ids) for ids in orders),'baseline':base_metrics,'arms':reports,
            'target_nll':target_nll,'zero_columns_frozen':True,'release_permitted':False,
            'note':'Matched updates and data, explicitly supplied LRs; not a tuned optimizer ranking or native quality proof.'}
