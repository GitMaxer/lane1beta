"""I-21 research controls. Explicit named state interventions, no new clock.
Not a production checkpoint or a physiological recovery prescription.
"""
import torch


def state_groups(core):
    cols=core.moe_cortex.columns
    return {
        'excitability': [(c.pyr,k) for c in cols for k in ('theta','theta_base','r_ip','ip_gain')],
        'membrane': [(c.pyr,k) for c in cols for k in ('v_s','v_d','v_a','refr')],
        'calcium': [(c.pyr,'ca') for c in cols]+[(core.life,'previous_ca')],
        'resources': [(core.chemistry,k) for k in ('zone_atp','zone_ado')],
        'synaptic_traces': [(getattr(c,'w_'+n),k) for c in cols for n in ('ff','fb','rec') for k in ('u_syn','z_pre','z_post','eligibility')],
    }


def state_bank(core):
    return {n:tuple(v.detach().clone() if isinstance(v,torch.Tensor) else float(v)
                    for o,k in refs for v in [getattr(o,k)]) for n,refs in state_groups(core).items()}


def state_transplant(core,source,names):
    import math
    live=state_groups(core); names=tuple(names);pending=[]
    if len(set(names))!=len(names) or any(n not in live or n not in source for n in names):
        raise ValueError('unknown/duplicate state group')
    for n in names:
        if len(live[n])!=len(source[n]):raise ValueError('state group length')
        for (o,k),x in zip(live[n],source[n]):
            v=getattr(o,k)
            if isinstance(v,torch.Tensor):
                if not isinstance(x,torch.Tensor) or x.shape!=v.shape or x.dtype!=v.dtype or not bool(torch.isfinite(x).all()):raise ValueError('state tensor')
                if n=='resources' and not bool(((x>=0)&(x<=1)).all()):raise ValueError('resource range')
                pending.append((o,k,x))
            else:
                if not isinstance(x,(int,float)) or not math.isfinite(x) or x<0:raise ValueError('state scalar')
                pending.append((o,k,float(x)))
    with torch.no_grad():
        for o,k,x in pending:
            if isinstance(x,torch.Tensor):getattr(o,k).copy_(x)
            else:setattr(o,k,x)


def head_only_update(loop,features,target):
    """Exactly the native projector update, no encoder/apical/Mesh learning.
    Caller must obtain features and commit the target after prediction.
    """
    w=loop.w_projector
    if not loop.learning_enabled or loop.mode!='normal' or target not in loop.token_to_col:
        raise ValueError('invalid head-only update')
    if features.shape!=(w.shape[0],) or not bool(torch.isfinite(features).all()):raise ValueError('features')
    with torch.no_grad():
        if getattr(loop,"decoder_axis",None) is not None:
            features=loop.decoder_input(features)
        x=features.to(w);logits=x@w;idx=loop.token_to_col[target]
        err=-logits.softmax(0);err[idx]+=1
        loss=float(-logits.log_softmax(0)[idx]);w.add_(torch.outer(x,err),alpha=loop.learning_rate)
        loop.last_loss=loss;loop.last_token_error=err.clone();loop.total_updates+=1
    return loss
