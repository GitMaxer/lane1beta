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
            or state not in CODES or geometry not in ("factor","simplex","split") or type(gain) not in (int,float)
            or not math.isfinite(gain) or not 0<=gain<=1 or type(permuted) is not bool):
        raise ValueError("Bounded exact finite epistemic cue required")
    if geometry=="split":return epistemic_split_cue(mesh,state,gain,permuted=permuted)[0]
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

def epistemic_split_cue(mesh,state,gain,*,permuted=False):
    """Fixed orthogonal carrier subspace with query-independent state coordinates.

    State is authenticated physical/scope metadata, never token identity.
    Remove content projection onto the four carrier axes, preserve normalized
    orthogonal content and mix bounded state simplex coordinates. The zero
    gain and degenerate cases remain exact native identity, with reasons.
    """
    if (type(mesh) is not torch.Tensor or mesh.ndim!=1 or len(mesh)<5 or not mesh.is_floating_point()
            or not bool(torch.isfinite(mesh).all()) or state not in SIMPLEX_CODES
            or type(gain) not in (int,float) or not math.isfinite(gain) or not 0<=gain<=1 or type(permuted) is not bool):
        raise ValueError("Bounded exact finite split epistemic cue required")
    if gain==0:return mesh,dict(split_status="zero_gain")
    if float(mesh.norm())<=1e-8:return mesh,dict(split_status="zero_mesh")
    n=F.normalize(mesh,dim=0)
    gen=torch.Generator(device="cpu").manual_seed(1962026);axes=[]
    for _ in range(4):
        v=torch.randn(len(n),generator=gen,dtype=torch.float32).to(n)
        for b in axes:v=v-torch.dot(v,b)*b
        if float(v.norm())<=1e-8:return mesh,dict(split_status="degenerate_basis")
        axes.append(F.normalize(v,dim=0))
    B=torch.stack(axes,dim=1);content=n-B@(B.T@n);cn=float(content.norm())
    # Relative to a unit mesh, an exactly in-span FP32 vector may leave
    # a ~2e-7 rounding artifact. Never normalize that into false content.
    if cn<=max(1e-8,32*torch.finfo(n.dtype).eps):
        return mesh,dict(split_status="degenerate_content",split_content_retention=cn)
    z=torch.tensor(SIMPLEX_CODES[PERMUTED[state] if permuted else state],dtype=n.dtype,device=n.device)
    z=F.normalize(z,dim=0);state_vec=B@z;content_vec=content/content.norm()
    out=F.normalize(content_vec+gain*state_vec,dim=0)
    state_projection=B.T@out;expected=float(gain/math.sqrt(1+gain*gain))
    receipt=dict(split_status="split",split_content_retention=cn,
        split_content_state_cosine=float(torch.dot(content_vec,state_vec)),
        split_state_projection_norm=float(state_projection.norm()),
        split_expected_projection_norm=expected,
        split_state_alignment=float(F.cosine_similarity(state_projection,z,dim=0)),
        split_basis_orthogonality_error=float((B.T@B-torch.eye(4,dtype=n.dtype,device=n.device)).abs().max()))
    # Near-span cancellation or low precision can amplify leaked state-axis
    # components even beyond the magnitude floor. Independently validate the
    # promised geometry; fail closed without modifying the native cue.
    tol=1e-5
    errs=(abs(receipt["split_content_state_cosine"]),abs(receipt["split_state_projection_norm"]-expected),
          abs(receipt["split_state_alignment"]-1.),receipt["split_basis_orthogonality_error"])
    if not all(math.isfinite(x) and x<tol for x in errs):
        receipt["split_status"]="unstable_geometry"
        return mesh,receipt
    return out,receipt
