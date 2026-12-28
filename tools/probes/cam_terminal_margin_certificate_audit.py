"""Independent NumPy rank-one terminal-margin certificate reconstruction."""
import numpy as np


def audit_certificate(W,post,X,Y,T,eos,u,*,expected_terminal_logits=None):
    assert u["certificate_kind"]=="terminal_margin_drift_v1" and u["eos_col"]==eos
    assert u["fit_rows"]==len(X) and u["terminal_rows"]==len(T)
    m=float(u["margin"]);R=float(u["radius"]);alpha=float(u["terminal_fraction"]);D=float(u["terminal_drift_cap"])
    assert .15<=m<=1 and 0<R<=2 and .5<=alpha<=1 and 0<D<=1.5
    v=W.shape[1];rivals=[j for j in range(v) if j!=eos]
    z=X@W;zt=T@W;orig=zt[:,eos]-zt[:,rivals].max(1)
    if expected_terminal_logits is None:
        # Independent arithmetic reproduces native within FP32 rounding.
        native=T.astype(np.float32)@W.astype(np.float32)
    else:
        native=np.asarray(expected_terminal_logits,np.float64)
        assert np.max(np.abs(native-zt))<2e-5
    native_orig=native[:,eos]-native[:,rivals].max(1)
    assert np.min(orig)>0 and np.min(native_orig)>0
    assert np.allclose(orig,u["terminal_original_margins"],atol=1e-8,rtol=0)
    assert np.allclose(native_orig,u["native_original_terminal_margins"],atol=3e-6,rtol=0)
    floors=np.maximum(m,alpha*np.maximum(orig,np.asarray(u["native_original_terminal_margins"],np.float64)))
    assert np.allclose(floors,u["terminal_required_margins"],atol=1e-8,rtol=0)
    allx=np.concatenate((X,T));r=[];U=[];g=[];kinds=[]
    def add(i,p,j,slack,kind):
        vec=np.zeros(v,np.float64)
        if p is not None:vec[p]+=1
        if j is not None:vec[j]-=1
        r.append(i);U.append(vec);g.append(slack);kinds.append(kind)
    for i,y in enumerate(Y):
        for j in range(v):
            if j!=y:add(i,y,j,z[i,y]-z[i,j]-m,"fit")
    for k in range(len(T)):
        for j in rivals:add(len(X)+k,eos,j,zt[k,eos]-zt[k,j]-floors[k],"terminal_margin")
        for j in range(v):
            add(len(X)+k,None,j,D,"terminal_drift")
            add(len(X)+k,j,None,D,"terminal_drift")
    r=np.asarray(r);U=np.stack(U);g=np.asarray(g)
    assert len(r)==u["constraints"]<2049
    lam=np.asarray(u["simplex_weights"],np.float64)
    assert len(lam)==len(r) and np.all(lam>=0) and abs(lam.sum()-1)<1e-10
    e=np.zeros((len(allx),v),np.float64);np.add.at(e,r,U*lam[:,None])
    dual=allx.T@e;nn=np.linalg.norm(dual);a0=float(lam@g);upper=a0+R*nn
    assert abs(upper-u["dual_upper"])<1e-7
    assert abs(a0-u["dual_a"])<1e-7 and abs(nn-u["dual_b"])<1e-7
    # Reconstruct the rounded witness even for a rejected candidate; only
    # an actually installed candidate is required to match the live W.
    hyp=(W+dual*(R*(1.-1e-6)/nn) if nn>1e-14 else W).astype(np.float32).astype(np.float64)
    actual_hyp=hyp-W
    lower=float((g+((allx@actual_hyp)[r]*U).sum(1)).min())
    assert abs(lower-u["rounded_primal_lower"])<2e-6
    assert abs(np.linalg.norm(actual_hyp)-u["rounded_candidate_norm"])<2e-6
    writes=u["actual_projector_atomic_writes"]
    assert u["protected_exact"] and u["physical_ticks"]==u["native_learn_batch_updates"]==0
    if writes:
        assert writes==1 and u["status"]=="certified_feasible"
        assert np.max(np.abs(post-hyp))<2e-6
        actual=post-W;assert np.linalg.norm(actual)<=R and u["rounded_candidate_norm"]<=R
        assert np.min(g+((allx@actual)[r]*U).sum(1))>=0
        assert u["native_fp32_primal_lower"]>0 and u["native_fp32_fit_margin"]>=m
        assert min(np.asarray(u["native_fp32_terminal_margins"])-floors)>=0
        assert u["native_fp32_terminal_max_logit_drift"]<=D
    else:
        assert np.array_equal(post,W)
        if u["status"]=="certified_infeasible":assert upper<0
        if u["status"]=="already_satisfied":assert float(g.min())>=-1e-8
    masses={k:float(lam[np.asarray(kinds)==k].sum()) for k in ("fit","terminal_margin","terminal_drift")}
    assert all(abs(masses[k]-u["dual_mass_by_constraint_family"][k])<1e-8 for k in masses)
    return dict(status=u["status"],upper=upper,lower=u["native_fp32_primal_lower"],writes=writes,
                dual_gap=u["duality_gap"],terminal_drift=u["native_fp32_terminal_max_logit_drift"],
                fit_rows=len(X),terminal_rows=len(T),dual_mass_by_target_kind=masses,
                fit_margin=u["native_fp32_fit_margin"],min_terminal_margin=min(u["native_fp32_terminal_margins"]),
                min_required=min(floors),terminal_margin_slack=min(np.asarray(u["native_fp32_terminal_margins"])-floors),
                radius=R,alpha=alpha,drift_cap=D)


def audit_exact_reference(W,X,Y,T,u):
    _,s,vh=np.linalg.svd(T,full_matrices=False)
    Q=vh[:int((s>max(1e-10,s.max()*1e-7)).sum())].T
    xp=X-(X@Q)@Q.T
    z=X@W;rows=[(i,int(y),j) for i,y in enumerate(Y) for j in range(W.shape[1]) if j!=y]
    lam=np.asarray(u["simplex_weights"],np.float64)
    assert len(lam)==len(rows) and np.all(lam>=0) and abs(lam.sum()-1)<1e-10
    dual=np.zeros_like(W);g=[]
    for l,(i,y,j) in zip(lam,rows,strict=True):
        dual[:,y]+=l*xp[i];dual[:,j]-=l*xp[i];g.append(z[i,y]-z[i,j])
    upper=float(lam@np.asarray(g)+u["radius"]*np.linalg.norm(dual))
    assert abs(upper-u["dual_upper"])<1e-7
    if u["status"]=="certified_infeasible":assert upper<u["margin"]
    return dict(status=u["status"],upper=upper)
