"""An event-local pair of participant vectors, upstream of the sole SLL projector.

Calibration uses two queries about each verified event. At inference only
aligned afferents, the request amplitude and physical cortical activity enter.
"""
import torch
import torch.nn.functional as F

from .detail_trace import check


def validate(basis, width):
    if not isinstance(basis,dict) or set(basis)!={"sites","axis","center"}:
        raise ValueError("Missing identity geometry")
    check(basis["sites"],(2,width))
    check(basis["axis"],(width,64))
    check(basis["center"],(width,64))
    s=basis["sites"]
    if (not ((s==0)|(s==1)).all() or not (s.sum(1)==1).all() or (s.sum(0)>1).any()
            or not basis["axis"].any() or basis["axis"][s.sum(0)>0].any()):
        raise ValueError("Ambiguous participant or focus sites")


@torch.no_grad()
def calibrate(frames, teachers):
    """Identify both aligned sensory addresses by exact crossed teaching contrasts."""
    if frames.ndim!=4 or len(frames)<2 or frames.shape[1]!=2 or frames.shape[-1]!=64:
        raise ValueError("Need paired role observations")
    n,_,width,_=frames.shape
    check(frames,(n,2,width,64))
    check(teachers,(n,2,64))
    x=F.normalize(frames,dim=-1)
    names=F.normalize(teachers,dim=-1)
    if not (names.norm(dim=-1)>0).all() or (names[:,0]==names[:,1]).all(1).any():
        raise ValueError("Missing or repeated participant")
    slots=torch.stack([torch.isclose(x,names[:,j,None,None,:]).all(dim=(0,1,3))
                       for j in range(2)]).float()
    # Only the between-question displacement can orient this binding.
    diff=(x[:,0]-x[:,1]).mean(0)
    if not diff.any():
        raise ValueError("No focus contrast")
    basis=dict(sites=slots,axis=diff/diff.square().sum(),center=x.mean((0,1)))
    validate(basis,width)
    return basis


@torch.no_grad()
def stage(vectors,shift,basis,strength):
    width=basis["sites"].shape[1]
    validate(basis,width)
    if vectors.ndim!=2 or vectors.shape[1]!=64:
        raise ValueError("Invalid aligned event")
    check(vectors,(len(vectors),64))
    check(strength,())
    if shift<0 or len(vectors)<shift+width or not strength:
        return vectors.new_zeros(2,64)
    x=F.normalize(vectors[shift:shift+width],dim=1)
    first,second=basis["sites"].to(x)@x
    alpha=(((x-basis["center"].to(x))*basis["axis"].to(x)).sum()+0.5).clamp(0,1)
    return torch.stack((torch.lerp(second,first,alpha),
                        torch.lerp(first,second,alpha)))*strength


@torch.no_grad()
def bind(pair,onset):
    """Local multiplicative coincidence and its shared energy. Silent onset = zero."""
    check(pair,(2,64))
    check(onset,(64,))
    local=onset.square()
    return pair.norm(dim=1,keepdim=True)*F.normalize(pair*(local+local.sum()),dim=1)
