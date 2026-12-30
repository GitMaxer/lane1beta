"""One fixed-angle, multi-rival Pareto feasibility diagnostic (detached only)."""
import itertools,math
import numpy as np
import torch
from credit import V,EOS,require,angle,THETA_MAX,TAU,DEFICIT_SCALE

MIN_DIRECTION_GAIN=1e-4
KKT_TOL=2e-8
ACTUAL_MARGIN_TOL=1e-6

def rivals(scores,target):
    """Fixed pre-write competitor set. Include EOS only when it is a rival;
    choose top3 nonEOS not target with deterministic first-index tie order."""
    require(scores.shape==(V,) and scores.dtype==torch.float32 and bool(torch.isfinite(scores).all()) and type(target)is int and 0<=target<V,"score/target")
    s=scores.clone();s[EOS]=-torch.inf;s[target]=-torch.inf
    top=[]
    for _ in range(3):
        j=int(s.argmax());top.append(j);s[j]=-torch.inf
    return ([EOS]+top) if target!=EOS else top

def minnorm_feasibility(A,b):
    """Min ||z|| subject to A z≥b, K≤4. Enumerate active sets of KKT system.
    A rows tangent vectors. A nonnegative dual supplies certified lower bound
    ||z||≥λ·b / ||Aᵀλ||; never infer infeasibility from numeric solver failure."""
    A=np.asarray(A,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    require(A.ndim==2 and 1<=A.shape[0]<=4 and b.shape==(A.shape[0],) and np.isfinite(A).all() and np.isfinite(b).all() and np.all(b>0),"Pareto matrix")
    K=len(b);G=A@A.T
    zbest=None;lam_best=None;normbest=math.inf;lb=0.;lb_lam=None
    for i in range(K):
        v=np.zeros(K);v[i]=1;den=np.linalg.norm(A[i])
        if den==0:return None,{"status":"INFEASIBLE_ZERO_TANGENT","lower_bound":None,"dual_lambda":v.tolist(),"required_norm":None}
        val=b[i]/den
        if val>lb:lb=float(val);lb_lam=v.copy()
    for size in range(1,K+1):
        for active in itertools.combinations(range(K),size):
            ij=list(active);M=G[np.ix_(ij,ij)]
            q=np.linalg.lstsq(M,b[ij],rcond=1e-12)[0]
            if np.max(np.abs(M@q-b[ij]))>KKT_TOL or np.min(q)<-KKT_TOL:continue
            lam=np.zeros(K);lam[ij]=np.maximum(q,0)
            z=A.T@lam;nn=float(np.linalg.norm(z))
            if nn>0:
                val=float(lam@b/nn)
                if val>lb:lb=val;lb_lam=lam.copy()
            elif float(lam@b)>0:
                return None,{"status":"INFEASIBLE_ZERO_COMBINATION","required_norm":None,"lower_bound":None,"dual_lambda":lam.tolist()}
            if nn<=0 or np.min(A@z-b)<-KKT_TOL:continue
            if nn<normbest:
                zbest=z;normbest=nn;lam_best=lam
    if lb>1.+KKT_TOL:
        return None,{"status":"INFEASIBLE_UNIT_BUDGET","lower_bound":lb,"required_norm":normbest if math.isfinite(normbest)else None,
                     "dual_lambda":lb_lam.tolist() if lb_lam is not None else None}
    if zbest is None or normbest>1.+KKT_TOL:
        return None,{"status":"UNASSESSED_KKT_NUMERIC","lower_bound":lb,"required_norm":normbest if math.isfinite(normbest)else None}
    # Since b_i>0, normalize up to unit if feasible; this only strengthens all inequalities.
    z=zbest/normbest
    require(np.min(A@z-b)>=-KKT_TOL,"rounded primal infeasible")
    return z,{"status":"FEASIBLE","required_norm":normbest,"lower_bound":lb,
              "dual_lambda":lam_best.tolist(),"min_primal_slack":float(np.min(A@z-b))}

def fixed_angle(global_margin):
    require(math.isfinite(global_margin),"finite margin")
    return THETA_MAX*max(0.,min(1.,(TAU-global_margin)/(TAU+DEFICIT_SCALE)))

def contrasts(e,target,rs):
    return [float(e[target]-e[r])for r in rs]

def propose(e,target,rs,global_margin,excluded=()):
    """Strict Pareto directional gains in all frozen rivals, fixed θ.
    If no feasible unit tangent, return no candidate, exact sham independent.
    No alternative angle/threshold/competitor selection to rescue a failure."""
    require(e.shape==(V,) and e.dtype==torch.float32 and bool(torch.isfinite(e).all()) and type(target)is int and 0<=target<V and len(rs)==(3 if target==EOS else 4) and len(set(rs))==len(rs) and target not in rs,"proposal shape")
    require((EOS in rs)==(target!=EOS) and all(type(r)is int and 0<=r<V for r in rs),"rival identity")
    theta=fixed_angle(global_margin)
    if theta==0:return None,e.clone(),{"status":"NO_LOW_MARGIN_TURN","theta":0.,"rivals":rs}
    d=e.double();scale=d.norm();require(bool(scale>0),"zero direction");u=d/scale
    Q=torch.zeros((len(rs),V),dtype=torch.float64)
    for i,r in enumerate(rs):Q[i,target]=1.;Q[i,r]=-1.
    a=Q@u
    require(bool((a>0).all()),"not a legitimate CE direction")
    # Orthonormal tangent basis excludes common-shift direction, preserves CE
    # zero-sum up to its original floating residual and cos(theta).
    one=torch.ones_like(u)/math.sqrt(V);one_perp=one-(one@u)*u
    require(float(one_perp.norm())>1e-10,"CE uniform degeneracy");one_perp/=one_perp.norm()
    A=Q-a[:,None]*u[None,:]-(Q@one_perp)[:,None]*one_perp[None,:]
    b=((1.-math.cos(theta))*a+MIN_DIRECTION_GAIN)/math.sin(theta)
    z,certificate=minnorm_feasibility(A.numpy(),b.numpy())
    # Sham excludes all constrained competitors and target incl EOS; equal angle.
    ids=[i for i in range(1000,1064)if i not in {target,EOS,*rs,*excluded}][:8]
    require(len(ids)==8,"sham support")
    basis=torch.stack((torch.ones(8,dtype=torch.float64),u[ids]),dim=1)
    U,S,_=torch.linalg.svd(basis,full_matrices=False);U=U[:,:int((S>S[0]*1e-12).sum())]
    sh=torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.],dtype=torch.float64);sh-=U@(U.T@sh)
    require(float(sh.norm())>1e-10,"sham tangent degenerate")
    zsh=torch.zeros_like(u);zsh[ids]=sh/sh.norm()
    def turn(v):return ((math.cos(theta)*u+math.sin(theta)*v)*scale).float()
    sham=turn(zsh);require(abs(angle(e,sham)-theta)<1e-6 and abs(float(sham.double().norm()/scale)-1.)<2e-7,"sham control mismatch")
    meta=dict(certificate,theta=theta,rivals=rs,minimum_direction_gain=MIN_DIRECTION_GAIN,requested_b=b.tolist(),sham_support=ids,
              sham_actual_angle=angle(e,sham))
    if z is None:return None,sham,meta
    cand=turn(torch.from_numpy(z))
    require(abs(angle(e,cand)-theta)<1e-6 and abs(float(cand.double().norm()/scale)-1.)<2e-7,"Pareto candidate norm or angle")
    observed=(Q@cand.double()-Q@d)/scale
    require(float(observed.min())>=MIN_DIRECTION_GAIN-2e-7,"float32 Pareto contrast failed")
    meta.update(candidate_actual_angle=angle(e,cand),normalized_direction_gains=observed.tolist(),
                normalized_sham_gains=((Q@sham.double()-Q@d)/scale).tolist())
    return cand,sham,meta
