"""Experimental causal factorization of scoped epistemic state.

The status comes from the authenticated bitemporal sidecar, not an inferred
truth value. The gate attempt count is from physical hippocampal ticks minus
actual theta-gate blocks in the current disposable trial. Positive source
means real consumed episodic continuation, not mere eligible membership.
No class or token identity enters the decoder.
"""
import math
import torch
import torch.nn.functional as F

STATES=("supported","pending","searched_miss","conflict","unknown","not_resident")
# Shared support/absence axis, scoped reason contrast, separate retry axis
# and opportunity contrast. These fixed directions contain no target tokens.
CODES={
    "supported":(1.,0.,0.,0.),
    "pending":(0.,0.,1.,-.5),
    "searched_miss":(0.,0.,1.,.5),
    "conflict":(-1.,.5,0.,0.),
    "unknown":(-1.,-.5,0.,0.),
    "not_resident":(0.,1.,1.,0.),
}
# Predeclared label-independent permutation of categorical carrier codes.
PERMUTED=dict(zip(STATES,("conflict","supported","unknown","pending","not_resident","searched_miss"),strict=True))
# Alternative preregistered regular-simplex task-family geometry. The three
# coarse physiological states have pairwise cosine -1/2 before reason
# contrasts; bounded contrasts preserve the individualized scope reasons.
_SQ3=math.sqrt(3.)/2.
SIMPLEX_CODES={
    "supported":(1.,0.,0.,0.),
    "pending":(-.5,-_SQ3,0.,-.25),
    "searched_miss":(-.5,-_SQ3,0.,.25),
    "conflict":(-.5,_SQ3,.25,0.),
    "unknown":(-.5,_SQ3,-.25,0.),
    "not_resident":(-.5,-_SQ3,.25,0.),
}


def classify_state(status,eligible,supported,elapsed,blocks):
    if (status not in ("known","known_not_resident","conflict","unknown")
            or type(eligible) is not bool or type(supported) is not bool
            or type(elapsed) is not int or type(blocks) is not int
            or not 0<=blocks<=elapsed
            or eligible!=(status=="known") or (supported and not eligible)):
        raise ValueError("Inconsistent authenticated scoped physical evidence")
    if supported:return "supported"
    if status=="conflict":return "conflict"
    if status=="unknown":return "unknown"
    if status=="known_not_resident":return "not_resident"
    return "searched_miss" if elapsed>blocks else "pending"


def epistemic_cue(mesh,state,gain,*,permuted=False,geometry="factor"):
    if (type(mesh) is not torch.Tensor or mesh.ndim!=1 or len(mesh)<5
            or not mesh.is_floating_point() or not bool(torch.isfinite(mesh).all())
            or state not in CODES or geometry not in ("factor","simplex") or type(gain) not in (int,float)
            or not math.isfinite(gain) or not 0<=gain<=1 or type(permuted) is not bool):
        raise ValueError("Bounded exact finite epistemic cue required")
    if gain==0 or float(mesh.norm())<=1e-8:return mesh
    n=F.normalize(mesh,dim=0)
    gen=torch.Generator(device="cpu").manual_seed(1962026)
    basis=[]
    # First axis is the exact previous signed Gaussian carrier. Additional
    # independent fixed carriers are orthogonalized against n and prior axes.
    for _ in range(4):
        v=torch.randn(len(n),generator=gen,dtype=torch.float32).to(n)
        v=v-torch.dot(v,n)*n
        for b in basis:v=v-torch.dot(v,b)*b
        if float(v.norm())<=1e-8:return mesh
        basis.append(F.normalize(v,dim=0))
    codes=CODES if geometry=="factor" else SIMPLEX_CODES
    code=torch.tensor(codes[PERMUTED[state] if permuted else state],dtype=n.dtype,device=n.device)
    tangent=F.normalize(torch.stack(basis,dim=1)@code,dim=0)
    return F.normalize(n+gain*tangent,dim=0)
