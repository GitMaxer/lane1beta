"""Local readout statistics for independently resampled, verified memories.

The teacher identifies equivalent observations of a field. For each teaching
event, marginalize the carrier over these observations. The physical history,
timing reads and labels stay fixed. No synthetic decisions count as support.
"""
import torch


@torch.no_grad()
def choose_detail_field(traces, concepts):
    """Pick a site by repeated lexical contrasts across independent events.

    The two questions for an event count once. Unrelated or ambiguous updates
    require another policy. The selector never observes evaluation prompts.
    """
    if (traces.ndim != 3 or traces.shape[1:] != (3,64) or not traces.is_floating_point()
            or not torch.isfinite(traces).all() or concepts.shape != (len(traces),)
            or concepts.dtype != torch.long or concepts.device != traces.device):
        raise ValueError("Invalid training contrast")
    values,counts=concepts.unique(return_counts=True)
    if len(values)<2 or counts.min()<2:
        raise ValueError("Need distinct repeated event labels")
    x=torch.nn.functional.normalize(traces.double(),dim=-1)
    similarities=torch.einsum("icd,jcd->cij",x,x)
    same=concepts[:,None]==concepts[None,:]
    distinct=~torch.eye(len(x),dtype=torch.bool,device=x.device)
    scores=similarities[:,same & distinct].mean(1)-similarities[:,~same].mean(1)
    best=int(scores.argmax())
    if scores[best]<=0 or int((scores==scores[best]).sum())!=1:
        raise ValueError("No unique informative memory field")
    return best,scores


@torch.no_grad()
def match_fields(memories, concepts):
    """Order two observed fields by independent, teacher-verified contrasts.

    Compare different events only. Both fields must independently prefer
    distinct read windows. A tie or a confound blocks the local commit.
    """
    if (memories.ndim!=3 or memories.shape[1:]!=(2,64)
            or not memories.is_floating_point() or not torch.isfinite(memories).all()
            or (memories.norm(dim=-1)==0).any() or concepts.shape!=(len(memories),2)
            or concepts.dtype!=torch.long):
        raise ValueError("Invalid field observations")
    u=torch.nn.functional.normalize(memories.double(),dim=-1)
    sim=torch.einsum("icd,jcd->cij",u,u)
    scores=[]
    for i in range(2):
        same=concepts[:,i,None]==concepts[None,:,i]
        # Compare identity with the other factor varying, so co-occurrence
        # cannot give both channels credit for the same contrast.
        other=concepts[:,1-i,None]!=concepts[None,:,1-i]
        if not (same & other).any() or not (~same & other).any():
            raise ValueError("Need crossed teaching evidence")
        scores.append(sim[:,same & other].mean(1)-sim[:,~same & other].mean(1))
    scores=torch.stack(scores)
    order=scores.argmax(1)
    if (order[0]==order[1] or (scores[:,0]==scores[:,1]).any() or (scores.amax(1)<=0).any()):
        raise ValueError("Ambiguous detail assignment")
    return order,scores


@torch.no_grad()
def moments(history, gains, traces, groups, labels):
    """E[X.T X], E[X.T Y] for independent within-field empirical draws.

    history, gains and labels have episode and physical-step axes. traces has
    one committed onset per episode. groups are training-only equivalence IDs.
    """
    if history.ndim != 3 or not history.numel():
        raise ValueError("Missing physical histories")
    n,t,width=history.shape
    if (gains.shape!=(n,t,3) or traces.shape!=(n,3,64) or groups.shape!=(n,3)
            or groups.dtype!=torch.long or labels.ndim!=3 or labels.shape[:2]!=(n,t)
            or labels.shape[-1]<2 or not (labels.sum(-1)==1).all()
            or not ((labels==0)|(labels==1)).all() or gains[:,0].any()
            or (gains<0).any() or (gains>1).any() or (traces.norm(dim=-1)==0).any()
            or not all(x.is_floating_point() and torch.isfinite(x).all()
                       for x in (history,gains,traces))):
        raise ValueError("Invalid or incomplete grouped observations")
    x=history.double()
    g=gains.double()
    u=traces.double()
    mu=torch.empty_like(u)
    correction=x.new_zeros(width+192,width+192)
    for k in range(3):
        part=slice(width+64*k,width+64*(k+1))
        for value in groups[:,k].unique():
            use=groups[:,k]==value
            observations=u[use,k]
            center=observations.mean(0)
            mu[use,k]=center
            residual=observations-center
            covariance=residual.T@residual/len(observations)
            correction[part,part]+=g[use,:,k].square().sum()*covariance
    expected=torch.cat((x,(g[...,None]*mu[:,None]).flatten(2)),2).flatten(0,1)
    return expected.T@expected+correction,expected.T@labels.flatten(0,1).double()
