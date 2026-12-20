"""One contrast axis from pairs of observed, event-gated SLL inputs.

The pairing is teaching metadata. No label, token ID, position or text is
required by either function. This rank-one model assumes two perspectives.
"""
import torch
import torch.nn.functional as F


def validate_product(params):
    if not isinstance(params,dict) or set(params)!={"center","axis","scale"}:
        raise ValueError("Missing contrast calibration")
    center,axis,scale=(params[n] for n in ("center","axis","scale"))
    if (not all(isinstance(v,torch.Tensor) and v.is_floating_point()
                and v.isfinite().all() for v in (center,axis,scale))
            or center.shape!=(64,) or axis.shape!=(64,) or scale.ndim!=0
            or scale<=0 or not torch.allclose(axis.norm(),axis.new_tensor(1.0))
            or axis[axis.abs().argmax()]<=0):
        raise ValueError("Corrupt contrast calibration")


@torch.no_grad()
def fit_ordered_basis(x, ridge):
    """Signed two-view contrast from trusted onset pairs in alternating order."""
    import math
    if (not isinstance(x,torch.Tensor) or x.ndim!=2 or x.shape[1]!=64 or
            len(x)<4 or len(x)%2 or not x.is_floating_point() or
            not torch.isfinite(x).all() or not (x.norm(dim=1)>0).all() or
            not math.isfinite(ridge) or ridge<=0):
        raise ValueError("Invalid ordered role observations")
    u=x.detach().cpu().double()
    center=u.mean(0)
    z=u-center
    sign=u.new_tensor([1.,-1.]).repeat(len(u)//2)
    gram=z.T@z
    gram.diagonal().add_(ridge)
    a=torch.linalg.solve(gram,z.T@sign)
    if not a.norm()>0:
        raise ValueError("Missing contrast")
    scale=1/a.norm()
    orientation=a[a.abs().argmax()].sign()
    params=dict(axis=a*scale*orientation,scale=scale,center=center)
    validate_product(params)
    return params,orientation


@torch.no_grad()
def fit_product(pairs):
    """Fit the unsigned direction of variation within an event."""
    if (pairs.ndim!=3 or pairs.shape[1:]!=(2,64) or len(pairs)<2
            or not pairs.is_floating_point() or not pairs.isfinite().all()
            or (pairs.norm(dim=2)==0).any()):
        raise ValueError("Need complete pairs of fresh observations")
    x=pairs.detach().cpu().double()
    center=x.mean((0,1))
    delta=x[:,0]-x[:,1]
    _,s,v=torch.linalg.svd(delta,full_matrices=False)
    if s[0]<=0 or s[0]-s[1]<=s[0]*max(delta.shape)*torch.finfo(s.dtype).eps:
        raise ValueError("No identifiable contrast axis")
    axis=v[0]*v[0,v[0].abs().argmax()].sign()
    scale=(((x-center)@axis).square().mean()).sqrt()
    params=dict(center=center,axis=axis,scale=scale)
    validate_product(params)
    return params


def _terms(u,params):
    centered=u.double()-params["center"].to(u.device)
    axis=params["axis"].to(centered)
    projection=(centered@axis).unsqueeze(-1)
    content=centered-projection*axis
    scale=params["scale"].to(centered)
    return axis,content,projection/scale,scale


@torch.no_grad()
def role_product(u,params,*,control="intact"):
    """Bilinear population pattern for the existing projector."""
    validate_product(params)
    if (u.shape!=(64,) or not u.is_floating_point() or not u.isfinite().all()
            or control not in ("intact","no-product","reverse")):
        raise ValueError("Invalid contrast input")
    return _product(u,params,control)


def _product(u,params,control="intact"):
    """Scalar or batched after validation at the caller's boundary."""
    _,content,amplitude,_=_terms(u,params)
    interaction=amplitude*content
    if control=="reverse":
        interaction=-interaction
    elif control=="no-product":
        interaction=torch.zeros_like(content)
    code=F.normalize(torch.cat((content,interaction),dim=-1),dim=-1).to(u)
    return torch.where(u.ne(0).any(dim=-1,keepdim=True),code,0.)


@torch.no_grad()
def product_credit(u,params,credit):
    """Local transpose of the onset code, holding the measured basis fixed."""
    validate_product(params)
    if (u.shape!=(64,) or credit.shape!=(128,) or u.device!=credit.device
            or not u.is_floating_point() or not credit.is_floating_point()
            or not u.isfinite().all() or not credit.isfinite().all()):
        raise ValueError("Invalid role-product credit")
    if not u.count_nonzero():
        return torch.zeros_like(u)
    axis,content,amplitude,scale=_terms(u,params)
    raw=torch.cat((content,amplitude*content))
    norm=raw.norm()
    if norm<=1e-12:
        # A degenerate direction carries no onset signal.
        return torch.zeros_like(u)
    unit=raw/norm
    grad=credit.to(unit)
    event,interaction=((grad-unit*(unit@grad))/norm).chunk(2)
    dc=event+amplitude*interaction
    return (dc-axis*(axis@dc)+axis*((content@interaction)/scale)).to(u)


@torch.no_grad()
def fit_transport(canonical, variants, ridge):
    """Local paired adaptation in the space unexplained by known event codes.

    Both matrices contain only normalized, physically observed 64D inputs.
    No token labels or question text are accepted. Null-space projection
    protects the span of every original teaching observation.
    """
    import math
    if (canonical.ndim!=2 or len(canonical)<2 or canonical.shape[1]!=64
            or canonical.shape!=variants.shape or not math.isfinite(ridge) or ridge<=0
            or not all(t.is_floating_point() and t.isfinite().all() and
                       torch.allclose(t.norm(dim=1), t.new_ones(len(t))) for t in (canonical,variants))):
        raise ValueError("Invalid pair of observed event matrices or ridge")
    x,y=canonical.double().cpu(),variants.double().cpu()
    _,s,v=torch.linalg.svd(x,full_matrices=False)
    span=v[s>s[0]*max(x.shape)*torch.finfo(s.dtype).eps]
    novel=y-(y@span.T)@span
    # Solve the regularized dual. Reproject to remove roundoff accumulated
    # in the small solve when several paired observations agree.
    gram=novel@novel.T
    gram.diagonal().add_(ridge)
    delta=novel.T@torch.cholesky_solve(x-y,torch.linalg.cholesky(gram))
    correction=delta-span.T@(span@delta)
    if not correction.isfinite().all():
        raise ValueError("Nonfinite event correction")
    return correction


@torch.no_grad()
def fit_shared_transport(canonical, variants, anchors, ridge, *, rank, full_sensor=False):
    """Learn a low-rank correction along shared within-pair changes only.

    Effectors live in the principal displacement subspace. Sensors can
    also use the remaining input. Anchors are original inputs from all teaching
    histories. Their desired displacement is zero. No intercept is fitted.
    """
    import math
    for t in (canonical, variants, anchors):
        if (not isinstance(t, torch.Tensor) or t.ndim != 2 or t.shape[1] != 64
                or not len(t) or not t.is_floating_point() or not t.isfinite().all()
                or not torch.allclose(t.norm(dim=1), t.new_ones(len(t)))):
            raise ValueError("Expected unit event rows")
    if (canonical.shape != variants.shape or len(canonical) < 2
            or type(rank) is not int or not 1 <= rank <= min(canonical.shape)
            or not math.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid pairing, rank or ridge")
    x, y, a = (t.double().cpu() for t in (canonical, variants, anchors))
    d = x - y
    _, s, vh = torch.linalg.svd(d, full_matrices=False)
    eps = s[0] * max(d.shape) * torch.finfo(s.dtype).eps
    if s[rank-1] <= eps or (rank < len(s) and s[rank-1] - s[rank] <= eps):
        raise ValueError("Unidentifiable displacement space")
    v = vh[:rank].T
    z = torch.cat((y, a))
    if not full_sensor:
        z = z @ v
    b = torch.cat((d, torch.zeros_like(a))) @ v
    gram = z.T @ z
    gram.diagonal().add_(ridge)
    weights = torch.linalg.solve(gram, z.T @ b)
    correction = (weights if full_sensor else v @ weights) @ v.T
    validate_transport(correction)
    return correction


def validate_transport(correction):
    if (not isinstance(correction,torch.Tensor) or correction.shape!=(64,64)
            or not correction.is_floating_point() or not correction.isfinite().all()):
        raise ValueError("Invalid event correction")


@torch.no_grad()
def transport(u,correction):
    validate_transport(correction)
    if u.shape!=(64,) or not u.is_floating_point() or not u.isfinite().all():
        raise ValueError("Invalid afferent event")
    v=u.double()
    return F.normalize(v+v@correction.to(v),dim=0).to(u)
