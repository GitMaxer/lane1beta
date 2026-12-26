"""Offline boundary-policy counterfactuals; intentionally not imported by runtime."""
import math
import torch


def _vector(v, name):
    if (not isinstance(v, torch.Tensor) or v.layout != torch.strided
            or not v.is_floating_point() or v.ndim != 1 or v.numel() == 0):
        raise ValueError(f"{name} must be a nonempty floating vector")
    out=v.detach().to(device="cpu",dtype=torch.float64,copy=True)
    lo,hi=map(float,torch.aminmax(out))
    if not math.isfinite(lo) or not math.isfinite(hi) or lo<0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return out


def source_blur(source, kernel, *, boundary="open"):
    """Zero-padded, source-renormalized, or mirror-wall source deposition.

    A voxel's emitted source is distributed by the supplied stencil.
    Mirror-wall reflects outside receiving indices at the face between
    voxels (e.g. -1 -> 0 and n -> n-1); unlike padding a signal by reflect,
    this is a source-to-destination *scatter*, conserving each source.
    Renormalization instead conditions each source on in-domain support.
    Neither alternative is an evolving PDE or a biological fit.
    """
    s,w=_vector(source,"source"),_vector(kernel,"kernel")
    if boundary not in ("open","renormalize","reflect") or w.numel()%2!=1:
        raise ValueError("invalid boundary policy or even kernel")
    kernel_mass=float(w.sum())
    if not math.isfinite(kernel_mass) or not math.isclose(kernel_mass,1.,rel_tol=1e-6,abs_tol=1e-8):
        raise ValueError("kernel must have unit mass")
    n=s.numel();radius=w.numel()//2
    # Match the native convolution's correlation orientation.
    dest=torch.arange(n)[:,None]+radius-torch.arange(w.numel())[None,:]
    admitted=(dest>=0)&(dest<n)
    deposits=s[:,None]*w[None,:]
    if boundary=="reflect":
        phase=dest.remainder(2*n)
        dest=torch.where(phase<n,phase,2*n-1-phase)
    else:
        if boundary=="renormalize":
            coverage=(admitted*w).sum(1)
            if bool(((coverage<=0)&(s>0)).any()):
                raise ValueError("source has no in-domain support")
            safe_cov=torch.where(coverage>0,coverage,torch.ones_like(coverage))
            deposits=deposits/safe_cov[:,None]*kernel_mass
        deposits=deposits[admitted]
        dest=dest[admitted]
    out=torch.zeros(n,dtype=torch.float64)
    out.scatter_add_(0,dest.flatten(),deposits.flatten())
    if not bool(torch.isfinite(out).all()):
        raise ValueError("source blur exceeds finite representation")
    return out


def finite_volume_diffusion_step(concentration, *, diffusion, dt, dx=1., boundary="reflect"):
    """One conservative/absorbing explicit face-flux step, no decay/source.

    No-flux wall (reflect) has zero outward face flux. Absorbing boundary
    uses zero concentration in exterior ghost cells. For positivity use
    Courant number D*dt/dx² <=1/2. Uniform grid, no physical Lane1 units.
    """
    c=_vector(concentration, "concentration")
    diffusion,dt,dx=map(float,(diffusion,dt,dx))
    if (not all(math.isfinite(x) for x in (diffusion,dt,dx))
            or diffusion<0 or dt<0 or dx<=0 or boundary not in ("reflect","absorbing")):
        raise ValueError("invalid diffusion configuration")
    alpha=diffusion*dt/dx**2
    if not math.isfinite(alpha) or not 0<=alpha<=.5:
        raise ValueError("explicit positivity bound exceeded")
    # Positive oriented flux moves mass from i into i+1. Outflow values
    # already include dt/grid scaling; sum of divergence telescopes.
    faces=torch.zeros(c.numel()+1,dtype=c.dtype)
    faces[1:-1]=alpha*(c[:-1]-c[1:])
    if boundary=="absorbing":
        faces[0]=-alpha*c[0]
        faces[-1]=alpha*c[-1]
    result=c+faces[:-1]-faces[1:]
    if not bool(torch.isfinite(result).all()) or bool((result<0).any()):
        raise ValueError("diffusion step exceeds nonnegative finite representation")
    before,after=float(c.sum()),float(result.sum())
    flux=float(faces[-1]-faces[0])
    return result,{"old_mass":before,"new_mass":after,"outward_boundary_flux":flux,
                   "closure_residual":after-before+flux,"courant":alpha}
