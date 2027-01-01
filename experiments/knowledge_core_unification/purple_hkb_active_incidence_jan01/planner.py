"""Fit-only proposal, metadata-only acquisition. Hypothetical responses are
computed from an already observed fit; never supplied to a source ledger,
never used as independent evidence, never issue a capability here.
"""


def _purple_checked(condition, message=None):
    """Explicit detached source/benchmark invariant, also under python -O."""
    if not condition:
        if message is None: raise AssertionError()
        raise AssertionError(message())

from itertools import combinations
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..purple_hkb_plucker_plane_jan01 import incidence as plane
from ..purple_hkb_plucker_line_jan01 import incidence as line
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_packed_domains_jan01.domains import slots

MODULE={1:line,2:plane}

def fit_only(lib,x,y,rank,eps):
    """Independent of selection-cal/guard: robust incidence and fit residual
    only. Select the least observed fit residual, then deterministic index.
    Important: not a certificate, even at small residual."""
    m=MODULE[rank];report={};eligible=[]
    for fam in range(lib.n):
        if not lib.current(fam):continue
        A=design(lib,fam,x)
        for axis in m.AXES:
            key=f'{fam}:{axis}';n=4
            if len(x)<(10 if rank==1 else 14):report[key]={'reason':'insufficient fit'};continue
            K,q=m.kernel(A,y,x[:,axis],n,eps);report[key]=q
            if K is None:continue
            try:
                anchors,theta=m.initial_theta(A,y,x[:,axis],n,K[5],K[6]);theta,_=m.refine(A,y,x[:,axis],n,anchors,theta)
                cand=m.Candidate(fam,axis,tuple(anchors),theta.astype('<f8').tobytes(),eps)
                residual=float(np.max(np.abs(m.predict(lib,cand,x)-y)));pred=m.predict(lib,cand,all_cells(0))
                report[key]={**q,'fit_max':residual,'finite_legal':bool(np.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all())}
                if residual<=eps and report[key]['finite_legal']:eligible.append((residual,fam,axis,cand))
            except (ValueError,np.linalg.LinAlgError) as e:report[key]={**q,'reason':str(e)}
    if not eligible:return None,report
    return min(eligible,key=lambda a:a[:3])[3],report

def compound(G,rank):
    """Cauchy-Binet: exterior-row Gram = compound of original row Gram.
    Exactly equivalent in real arithmetic; only a selection heuristic here."""
    idx=np.asarray(list(combinations(range(5),rank+1)))
    return np.linalg.det(G[idx[:,None,:,None],idx[None,:,None,:]])

def projected(Gs,rank,Q,eps):
    C=np.zeros((10,10));d2=0.
    for G,n in Gs:
        scale=max(np.linalg.eigvalsh(G)[-1],1e-30)
        C+=compound(G/scale,rank);d2+=n*eps**2/scale
    S=Q.T@C@Q;ev=np.linalg.eigvalsh((S+S.T)*.5);sigma=np.sqrt(max(0.,ev[0]));top=np.sqrt(max(0.,ev[-1]));delta=np.sqrt(d2)
    return S,sigma,top,delta

def setup(lib,c,x,y,pool,rank):
    m=MODULE[rank];a=c.axis;A=design(lib,c.fam,x);P=design(lib,c.fam,pool);yp=m.predict(lib,c,pool);H=np.column_stack((A,.5-y));hp=np.column_stack((P,.5-yp))
    U=m.line_from_theta(c.theta(),4,c.anchors)if rank==1 else m.plane_from_theta(c.theta(),4,c.anchors)
    p=m.wedge(U[:,0],U[:,1])if rank==1 else m.wedge3(U[:,0],U[:,1],U[:,2]);Q=np.linalg.svd(p.reshape(1,10),full_matrices=True)[2][1:].T
    _,d,_=m.chart(U);d=d.reshape(4,rank);Gs=[(H[x[:,a]==i].T@H[x[:,a]==i],int(np.count_nonzero(x[:,a]==i)))for i in range(4)]
    As=[A[x[:,a]==i].T@A[x[:,a]==i]for i in range(4)];allowed=all_cells(0);D=design(lib,c.fam,allowed);Dmax=[float(np.linalg.norm(D[allowed[:,a]==i],axis=1).max())for i in range(4)]
    return A,P,hp,Q,d,Gs,As,Dmax

def metric(Gs,As,rank,Q,d,Dmax,eps):
    S,sigma,top,delta=projected(Gs,rank,Q,eps)
    obs=[float(np.sqrt(max(0.,np.linalg.eigvalsh(d.T@A@d)[0])))for A in As]
    # Conservative-shape proxy: relative incidence radius times worst local
    # chart amplification. Not a certified global bound. Bias toward robust
    # minimum directions, avoids raw volume ignoring weakest category.
    amp=max(n/max(s,1e-15)for n,s in zip(Dmax,obs));radius=delta/max(sigma,1e-15)
    return radius*(1+amp),dict(proxy=float(radius*(1+amp)),sigma9=float(sigma),condition=float(sigma/max(top,1e-15)),delta=float(delta),radius=float(radius),chart_min=min(obs))

def greedy_score(As,d):
    # Strong label-free D-optimal competitor over full unconstrained
    # per-category four-dimensional coefficient designs, with chart support.
    # Fixed scale-relative ridge only for sorting singular design proposals.
    return sum(np.linalg.slogdet(A+np.eye(4)*1e-9)[1]for A in As)+sum(np.linalg.slogdet(d.T@A@d+np.eye(d.shape[1])*1e-9)[1]for A in As)

def select(lib,c,x,y,pool,budget,rank,method,seed):
    t=perf_counter();pool=np.asarray(pool,dtype=int).reshape(-1,6);_purple_checked((len(pool) == len({tuple(z) for z in pool})));_purple_checked((not {tuple(z) for z in x} & {tuple(z) for z in pool}));_purple_checked(((slots(pool) == 0).all()))
    if budget>len(pool):return dict(state='infeasible_capacity',picked=[],budget=budget,pool=len(pool))
    if c is None:return dict(state='no_fit_proposal',picked=[],budget=budget,pool=len(pool))
    _,P,H,Q,d,Gs,As,Dmax=setup(lib,c,x,y,pool,rank);eps=c.fit_eps
    _,initial=metric(Gs,As,rank,Q,d,Dmax,eps);left=list(np.random.default_rng(seed).permutation(len(pool)));picked=[];steps=[];work=0
    for _ in range(budget):
        opts=[]
        for j in (left[:1]if method=='passive'else left):
            i=int(pool[j,c.axis]);gg=Gs.copy();aa=As.copy();gg[i]=(gg[i][0]+np.outer(H[j],H[j]),gg[i][1]+1);aa[i]=aa[i]+np.outer(P[j],P[j]);work+=1
            if method=='incidence':score=-metric(gg,aa,rank,Q,d,Dmax,eps)[0]
            elif method=='greedy':score=greedy_score(aa,d)
            elif method=='passive':score=0.
            else:raise ValueError(method)
            opts.append((score,j,gg,aa))
        best=max(opts,key=lambda a:a[0]);_,j,Gs,As=best;left.remove(j);picked.append(tuple(map(int,pool[j])));_,q=metric(Gs,As,rank,Q,d,Dmax,eps);steps.append(q)
    # Hypothetical complete eligible-pool proxy indicates selection potential,
    # never proves the actual source values/noise can satisfy the gate.
    full_g,full_a=Gs.copy(),As.copy()
    for j in left:
        i=int(pool[j,c.axis]);full_g[i]=(full_g[i][0]+np.outer(H[j],H[j]),full_g[i][1]+1);full_a[i]=full_a[i]+np.outer(P[j],P[j])
    _,full=metric(full_g,full_a,rank,Q,d,Dmax,eps)
    digest=sha256(bytes(n for z in picked for n in z)).hexdigest()
    return dict(state='proposed_evidence_not_issued',method=method,picked=picked,pool=len(pool),budget=budget,fit_only_family=c.fam,fit_only_axis=c.axis,fit_only_eps=eps,initial_proxy=initial,steps=steps,full_hypothetical_pool=full,work_candidates=work,wall_ms=(perf_counter()-t)*1000,coordinate_digest=digest)

def directional_options(H,D,p,rank,max_anchors=8):
    """Hypothetical finite intersection candidate transforms. Only a fixed
    shortlist, never interpreted as an actual certificate."""
    E=np.eye(5);Dh=np.column_stack((D,np.zeros(len(D))));rows=[]
    for h in combinations(H,rank):
        wedge=MODULE[rank].wedge if rank==1 else MODULE[rank].wedge3
        T=np.asarray([wedge(l,*h)for l in E]);den=float(T[-1]@p);norm=float(np.linalg.norm(np.asarray(h)[:,:4],2));quality=abs(den)/max(norm,1e-18)
        if quality>1e-12:rows.append((quality,T,den,norm))
    rows.sort(key=lambda t:t[0],reverse=True);rows=rows[:max_anchors]
    return [(T[-1],Dh@T,den,norm)for _,T,den,norm in rows]

def directional_metric(Gs,rank,Q,p,opts,Dnorm,eps):
    S,sigma,top,delta=projected(Gs,rank,Q,eps);rho=delta/max(sigma,1e-15)
    if rho>=1 or not sigma:return float('inf')
    cmin=np.sqrt(1-rho*rho);ev,V=np.linalg.eigh((S+S.T)*.5)
    if ev[0]<=0:return float('inf')
    # Direction-specific sensitivity surrogate around the fit-derived P.
    # The actual certificate later reconstructs its own kernel/SVD/radius.
    R=(Q@V)/np.sqrt(ev);scale=delta/cmin;worst=0.
    for anchors,norms in zip(opts,Dnorm):
        best=np.full(len(norms),np.inf)
        for den_l,numer_l,den,norm in anchors:
            bd=scale*np.linalg.norm(den_l@R);low=abs(den)-bd
            if low<=1e-12:continue
            center=(numer_l@p)/den;bn=scale*np.linalg.norm(numer_l@R,axis=1)
            b=(bn+abs(center)*bd)/low+np.sqrt(rank)*eps*norm*norms/(cmin*low)
            best=np.minimum(best,b)
        worst=max(worst,float(best.max()))
    return worst

def select_directional(lib,c,x,y,pool,budget,rank,seed,shortlist=8):
    """Two-stage bounded metadata beam: incidence proxy shortlist then
    directional finite-intersection sensitivity. Acquisition only, no source
    outcomes are queried, no acceptance threshold changed."""
    t=perf_counter();pool=np.asarray(pool,dtype=int).reshape(-1,6);_purple_checked((len(pool) == len({tuple(z) for z in pool})));_purple_checked((not {tuple(z) for z in x} & {tuple(z) for z in pool}));_purple_checked(((slots(pool) == 0).all()))
    if budget>len(pool):return dict(state='infeasible_capacity',picked=[],budget=budget,pool=len(pool))
    if c is None:return dict(state='no_fit_proposal',picked=[],budget=budget,pool=len(pool))
    A,P,H,Q,d,Gs,As,Dmax=setup(lib,c,x,y,pool,rank);eps=c.fit_eps;m=MODULE[rank]
    U=m.line_from_theta(c.theta(),4,c.anchors)if rank==1 else m.plane_from_theta(c.theta(),4,c.anchors);p=m.wedge(U[:,0],U[:,1])if rank==1 else m.wedge3(U[:,0],U[:,1],U[:,2])
    H0=np.column_stack((A,.5-y));Hs=[H0[x[:,c.axis]==i]for i in range(4)];cells=all_cells(0);D=design(lib,c.fam,cells);Ds=[D[cells[:,c.axis]==i]for i in range(4)];Dn=[np.linalg.norm(v,axis=1)for v in Ds]
    opts=[directional_options(h,f,p,rank)for h,f in zip(Hs,Ds)];initial_dir=directional_metric(Gs,rank,Q,p,opts,Dn,eps);_,initial=metric(Gs,As,rank,Q,d,Dmax,eps);left=list(np.random.default_rng(seed).permutation(len(pool)));picked=[];steps=[];work=0;directional_work=0
    for _ in range(budget):
        proxy=[]
        for j in left:
            i=int(pool[j,c.axis]);gg=Gs.copy();aa=As.copy();gg[i]=(gg[i][0]+np.outer(H[j],H[j]),gg[i][1]+1);aa[i]=aa[i]+np.outer(P[j],P[j]);work+=1
            score=metric(gg,aa,rank,Q,d,Dmax,eps)[0];proxy.append((score,j,gg,aa))
        proxy.sort(key=lambda z:z[0]);beam=[]
        # Include the strongest full-design shortlist too: otherwise
        # incidence-only filtering may omit a needed category direction.
        other=sorted(proxy,key=lambda z:greedy_score(z[3],d),reverse=True)[:shortlist]
        chosen={z[1]:z for z in proxy[:shortlist]+other}
        for score,j,gg,aa in chosen.values():
            i=int(pool[j,c.axis]);hs=Hs.copy();hs[i]=np.vstack((hs[i],H[j]));op=opts.copy();op[i]=directional_options(hs[i],Ds[i],p,rank);q=directional_metric(gg,rank,Q,p,op,Dn,eps);directional_work+=1;beam.append((q,score,j,gg,aa,hs,op))
        q,_,j,Gs,As,Hs,opts=min(beam,key=lambda z:z[:2]);left.remove(j);picked.append(tuple(map(int,pool[j])));_,r=metric(Gs,As,rank,Q,d,Dmax,eps);steps.append({**r,'directional_proxy':q})
    full_g,full_a=Gs.copy(),As.copy()
    for j in left:
        i=int(pool[j,c.axis]);full_g[i]=(full_g[i][0]+np.outer(H[j],H[j]),full_g[i][1]+1);full_a[i]=full_a[i]+np.outer(P[j],P[j])
    _,full=metric(full_g,full_a,rank,Q,d,Dmax,eps)
    return dict(state='proposed_evidence_not_issued',method='directional',picked=picked,pool=len(pool),budget=budget,fit_only_family=c.fam,fit_only_axis=c.axis,fit_only_eps=eps,initial_proxy={**initial,'directional_proxy':initial_dir},steps=steps,full_hypothetical_pool=full,work_candidates=work,directional_candidates=directional_work,wall_ms=(perf_counter()-t)*1000,coordinate_digest=sha256(bytes(n for z in picked for n in z)).hexdigest())
