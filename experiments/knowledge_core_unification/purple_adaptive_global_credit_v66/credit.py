"""Offline bounded local teacher-credit proposal and matched mechanical controls.

No runtime hook or decoder mutation. A mechanical comparison does not imply
actual knowledge acquisition or eligibility to alter a live native writer.
"""
from collections import Counter
import math
import torch

EOS=50256;V=50257
THETA_MAX=.35;TAU=.25;DEFICIT_SCALE=1.
MIN_RESIDUAL_FRACTION=.05;ANCHORS=4;REL_DOSE_TOL=2e-5
MAX_DOSE_MATCH_ATTEMPTS=3

def require(c,msg):
    if not c:raise ValueError(msg)

def gate(w):
    """Conservative detached proposal eligibility from *already authenticated*
    receipt join. This is not a live authorization protocol."""
    if w.get("scope")!="TRAINING_OBSERVED":return {"eligible":False,"reasons":["FREE_OR_UNKNOWN_SCOPE"]}
    if w.get("eventful") is False:return {"eligible":False,"reasons":["NO_EVENT"]}
    if w.get("eventful") is not True:return {"eligible":False,"reasons":["MISSING_EVENT_WITNESS"]}
    identity=w.get("source_identity")
    if (w.get("teacher_current") is not True or w.get("source_current") is not True or w.get("source_match") is not True
        or not isinstance(identity,str) or not identity or w.get("teacher_source_identity")!=identity or w.get("selected_source_identity")!=identity):
        return {"eligible":False,"reasons":["WRONG_OR_STALE_TEACHER_SOURCE"]}
    p=w.get("position");t=w.get("target");ph=w.get("phase");prefix=w.get("prefix")
    legal=(type(p) is int and type(t) is int and 0<=t<V and ph in ("ONSET","STOP") and isinstance(prefix,list))
    legal=legal and ((ph=="ONSET" and p==0 and t!=EOS and not prefix) or
                     (ph=="STOP" and p==1 and t==EOS and len(prefix)==1 and type(prefix[0]) is int and 0<=prefix[0]<EOS and prefix[0]==w.get("observed_onset_target")))
    if not legal:return {"eligible":False,"reasons":["UNSUPPORTED_TEACHER_PHASE_PREFIX"]}
    if w.get("score_bytes_verified") is not True:return {"eligible":False,"reasons":["MISSING_SCORE_WITNESS"]}
    reasons=[]
    row=w.get("selected_row")
    if row is None:
        reasons.append("ROWLESS_TEACHER_STOCK_ONLY")
    elif type(row) is not int or row<0 or w.get("row_current") is not True or w.get("source_authority") is not True:
        reasons.append("UNAUTHORIZED_OR_STALE_SELECTED_ROW")
    if not isinstance(w.get("selected_fact"),str) or not w["selected_fact"] or w.get("fact_current") is not True or type(w.get("fact_row")) is not int or w.get("fact_row")!=row or w.get("fact_source_identity")!=identity or w.get("fact_epoch")!=w.get("registry_epoch"):
        reasons.append("SELECTED_FACT_UNAVAILABLE")
    if type(w.get("selected_epoch")) is not int or type(w.get("registry_epoch")) is not int or w["selected_epoch"]!=w["registry_epoch"]:
        reasons.append("SELECTED_EPOCH_UNCERTIFIED")
    if w.get("owner_parity") is not True:reasons.append("STRICT_OWNER_PARITY_UNCERTIFIED")
    if w.get("A_qualified") is not True:reasons.append("ACQUIRED_A_UNQUALIFIED")
    return {"eligible":not reasons,"reasons":reasons or ["DETACHED_PROPOSAL_QUALIFIED_ONLY"]}

def margins(s,t):
    require(s.dtype==torch.float32 and s.shape==(V,) and bool(torch.isfinite(s).all()) and type(t)is int and 0<=t<V,"full finite native scores")
    zz=s.clone();zz[t]=-torch.inf
    r=int(zz.argmax());g=float(s[t]-s[r])
    n=zz.clone();n[EOS]=-torch.inf;nr=int(n.argmax())
    return {"winner":int(s.argmax()),"target_rank":1+int((s>s[t]).sum()),"global_rival":r,"non_eos_rival":nr,
            "global_margin":g,"non_eos_margin":float(s[t]-s[nr]),"eos_margin":float(s[t]-s[EOS]) if t!=EOS else None}

def angle(a,b):
    ad=a.double();bd=b.double();den=ad.norm()*bd.norm()
    require(bool(den>0),"angle of zero direction")
    return float(torch.acos(torch.clamp((ad@bd)/den,-1.,1.)))

def bounded_directions(e,t,r,g,excluded=()):
    """Degree of turn depends only on signed global teacher margin, not held
    outcomes. Same CE direction norm; sham tangent with matched angle.
    For correct high-gap samples return unchanged CE to isolate dose."""
    require(e.shape==(V,) and e.dtype==torch.float32 and bool(torch.isfinite(e).all()) and type(t)is int and type(r)is int and 0<=t<V and 0<=r<V and t!=r and math.isfinite(g),"direction input")
    d=e.double();scale=d.norm();require(bool(scale>0),"zero CE direction");u=d/scale
    deficit=TAU-g
    q=torch.zeros_like(u);q[t]=2**-.5;q[r]=-2**-.5
    alpha=float(u@q)
    beta=math.acos(max(-1.,min(1.,alpha)))
    theta=min(THETA_MAX*max(0.,min(1.,deficit/(TAU+DEFICIT_SCALE))),beta)
    if theta<=1e-12:return e.clone(),e.clone(),{"turn":0.,"reason":"HIGH_MARGIN_OR_ALIGNED"}
    z=q-(u@q)*u
    if float(z.norm())<=1e-10:return e.clone(),e.clone(),{"turn":0.,"reason":"NO_GLOBAL_TANGENT"}
    z=z/z.norm()
    bad={t,r,EOS,*excluded}
    ids=[i for i in range(1000,1064)if i not in bad][:8]
    require(len(ids)==8,"insufficient sham support")
    uu=u[ids];a=torch.stack([torch.ones_like(uu),uu],dim=1)
    U,S,_=torch.linalg.svd(a,full_matrices=False)
    rank=int((S>S[0]*1e-12).sum());U=U[:,:rank]
    zz=torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,-1.],dtype=torch.float64)
    zz=zz-U@(U.T@zz)
    if float(zz.norm())<=1e-9:
        return e.clone(),e.clone(),{"turn":0.,"reason":"NO_SHAM_TANGENT"}
    sh=torch.zeros_like(u);sh[ids]=zz/zz.norm()
    candidate=((math.cos(theta)*u+math.sin(theta)*z)*scale).float()
    sham=((math.cos(theta)*u+math.sin(theta)*sh)*scale).float()
    require(abs(float(candidate.double().norm()/scale)-1.)<2e-7 and abs(float(sham.double().norm()/scale)-1.)<2e-7,"norm mismatch")
    require(abs(angle(e,candidate)-theta)<1e-6 and abs(angle(e,sham)-theta)<1e-6,"angle mismatch")
    # Target-aware direction affects only teacher proposal; separate EOS vs nonEOS competitor.
    return candidate,sham,{"turn":theta,"reason":"LOW_GLOBAL_MARGIN","sham_support":ids}

def select_anchors(history,current_source):
    """Most recent maximal four distinct prior source×phase reads, excludes
    the current source, not a held/target-based selection; no claim acquired."""
    seen=set();out=[]
    for r in reversed(history):
        k=(r["source"],r["phase"])
        if r["source"]==current_source or k in seen:continue
        seen.add(k);out.append(r)
        if len(out)==ANCHORS:break
    return list(reversed(out))

def protect(x,anchors):
    """Projected teacher input preserves observed previous anchor score rows
    mechanically. Norm matched, with explicit refusal for tiny nullspace."""
    require(x.ndim==1 and x.dtype==torch.float32 and bool(torch.isfinite(x).all()) and float(x.norm())>0,"invalid read")
    if not anchors:return x.clone(),{"rank":0,"residual_fraction":1.,"status":"NO_PRIOR_OBSERVATION"}
    X=torch.stack([a["read"] for a in anchors]).double()
    require(X.shape[1]==len(x) and bool(torch.isfinite(X).all()),"anchor read shape")
    _,S,Vh=torch.linalg.svd(X,full_matrices=False)
    rank=int((S>S[0]*1e-8).sum());basis=Vh[:rank]
    p=x.double()-basis.T@(basis@x.double())
    frac=float(p.norm()/x.double().norm())
    if frac<MIN_RESIDUAL_FRACTION:return None,{"rank":rank,"residual_fraction":frac,"status":"INSUFFICIENT_PROTECTED_COMPONENT"}
    p=(p*x.double().norm()/p.norm()).float()
    return p,{"rank":rank,"residual_fraction":frac,"status":"PRIOR_OBSERVATION_PROJECTED",
              "anchor_dot_max":float((X@p.double()).abs().max()),"gain_scale_for_norm":1./frac}

def apply_matched(W,x,e,gain,target_norm,writer):
    """Private same-pre-W clone; match actual rounded norm, never held labels.
    Attempt cap fixed. Failed matching returns diagnostic state, no admission."""
    require(math.isfinite(gain) and gain>=0 and math.isfinite(target_norm) and target_norm>0,"invalid dose")
    w=None;raw=applied=0.;g=float(gain)
    for i in range(MAX_DOSE_MATCH_ATTEMPTS):
        attempted_g=g
        w=W.clone()
        raw,applied=writer(w,x,e,g,optimizer="sgd",weight_decay=0.)
        require(math.isfinite(raw) and math.isfinite(applied) and raw>=0 and applied>=0,"native dose")
        err=abs(applied-target_norm)/target_norm
        if err<=REL_DOSE_TOL:return w,{"qualified":True,"gain":g,"attempts":i+1,"requested_norm":raw,"actual_norm":applied,"rel_error":err}
        if applied<=0:break
        g*=target_norm/applied
        if not math.isfinite(g) or g<gain*.95 or g>gain*1.05:break
    return None,{"qualified":False,"gain":attempted_g,"attempts":i+1,"requested_norm":raw,"actual_norm":applied,"rel_error":err}
