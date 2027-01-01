"""Independent actual-measurement dual bounds for finite categorical outputs.

For feasible b, |A b - y|<=eps. Given candidate b0, let e=eps+|A b0-y|.
For any output d and any w, d·(b-b0)=w·A(b-b0)+(d-A^T w)·(b-b0).
If exact allowed rowspace is spanned, residual term uses projected coefficient
radius ||e||_2/sigma_min(A|scope). Numerical duals (including LP) are checked
and charged for reconstruction error; solver status is never a proof.
"""
from hashlib import sha256
from time import perf_counter
import numpy as np
from ..purple_hkb_active_incidence_jan01.planner import MODULE
from ..purple_hkb_boolean_route_jan01.lookup import design
from ..purple_hkb_scope_identifiability_jan01.scope import structural_upper,certify_rows
from ..purple_hkb_triple_route_jan01.routes import all_cells
from ..purple_hkb_mixed_transfer_jan01.gate import EPS

ROUND=128*np.finfo(float).eps

def dual_bound(A,y,beta,D,upper,eps,lp=False,lp_limit=256):
    t=perf_counter();A=np.asarray(A,float);D=np.asarray(D,float);y=np.asarray(y,float);beta=np.asarray(beta,float)
    if len(A)==0 or not np.isfinite(A).all()or not np.isfinite(D).all()or not np.isfinite(y).all():return None,dict(reason='no finite measured support')
    scope,meta=certify_rows(D,A,upper)
    if scope is None:return None,dict(reason='actual fit misses exact allowed rowspace',span=meta)
    # Full algebraic rank is simplest; for reduced exact rank, both D and A
    # mathematically live in one structural rowspace and only projections
    # enter observable outputs. Numerical residual is charged below.
    X=A@scope.T;F=D@scope.T;s=np.linalg.svd(X,compute_uv=False)
    if s[-1]/s[0]<1e-4:return None,dict(reason='unstable measured rowspace',span=meta)
    e=eps+abs(A@beta-y);radius=float(np.linalg.norm(e)/s[-1]);n=len(A);W=F@np.linalg.pinv(X,rcond=1e-12)
    anorm=float(np.linalg.norm(A,2));d_norm=np.linalg.norm(D,axis=1);bnorm=float(np.linalg.norm(beta))
    # Explicit IEEE slack (small stable matrices, conditional numerical
    # proof; not interval arithmetic). Bound uses actual dual residual,
    # never assumed zero from solver or pseudoinverse.
    def evaluate(w,d,j):
        q=float(np.linalg.norm(d-w@A));round_err=ROUND*(d_norm[j]+float(np.linalg.norm(w))*anorm+1.)
        obs=float(abs(w)@e)+ROUND*(float(abs(w)@np.ones(n))*(anorm*bnorm+1.)+1.)
        return obs+(q+round_err)*radius,q
    z=np.asarray([evaluate(w,d,j)for j,(w,d)in enumerate(zip(W,D))]);best=z[:,0].copy();res=z[:,1].copy();pinv=best.copy();calls=wins=fail=0
    if lp:
        try:from scipy.optimize import linprog
        except ImportError:linprog=None
        # All rows remain actual measured fit constraints. L1 dual maximizes
        # useful witness efficiency without changing candidate coefficient.
        # Objective normalized by eps for stable solver arithmetic.
        if linprog:
            mat=np.concatenate((X.T,-X.T),axis=1);cost=np.concatenate((e,e))/eps
            # Need only improve outputs not already within target EPS; fixed
            # deterministic worst-first budget, no cal/guard/held labels.
            order=np.argsort(-best,kind='stable')
            for j in order:
                if best[j]<=EPS or calls>=lp_limit:break
                calls+=1
                try:
                    r=linprog(cost,A_eq=mat,b_eq=F[j],bounds=(0,None),method='highs',options={'time_limit':.25,'maxiter':1000})
                    if not r.success or not np.isfinite(r.x).all():fail+=1;continue
                    w=r.x[:n]-r.x[n:];v,q=evaluate(w,D[j],j)
                    if v<best[j]:best[j]=v;res[j]=q;wins+=1
                except (ValueError,np.linalg.LinAlgError):fail+=1
    return best,dict(reason=None,span=meta,projected_radius=radius,pinv_max=float(pinv.max()),dual_max=float(best.max()),pinv_qualified=int(np.count_nonzero(pinv<=EPS)),dual_qualified=int(np.count_nonzero(best<=EPS)),outputs=len(D),lp_calls=calls,lp_wins=wins,lp_failed=fail,max_reconstruction_residual=float(res.max()),wall_ms=(perf_counter()-t)*1000)

def incidence_outputs(m,rank,A,y,z,D,dz,eps,c):
    """Existing incidence mathematics, per-output vectors rather than only
    category maxima. All inputs actual fit; optional direct proof can complement
    individual outputs, never a new assumption or threshold."""
    K,meta=m.kernel(A,y,z,4,eps);out=np.full(len(D),np.inf);metrics=[]
    if K is None:return out,dict(reason=meta['reason'],categories=[])
    p,_,delta,s9,radius,*_=K
    try:
        U=m.line_from_theta(c.theta(),4,c.anchors)if rank==1 else m.plane_from_theta(c.theta(),4,c.anchors);ph=m.align(m.orient(m.wedge(U[:,0],U[:,1])if rank==1 else m.wedge3(U[:,0],U[:,1],U[:,2])),p);eta=radius+float(np.linalg.norm(ph-p))+64*np.finfo(float).eps
        b,d,l=m.chart(U);N=np.linalg.svd(U.T,full_matrices=True)[2][rank+1:].T
        if eta>m.MAX_ETA or l<=eta+m.CHART:return out,dict(reason='global chart uncertainty',eta=eta,categories=[])
    except (ValueError,np.linalg.LinAlgError)as e:return out,dict(reason=str(e),categories=[])
    coeff=c.coefficients()
    for j in range(4):
        X=A[z==j];Y=y[z==j]-.5;beta=coeff[j];h=np.r_[beta,1.];mask=dz==j;d0=D[mask]
        direct,dm=m.directional_category(X,Y,d0,beta,eps,K,d,True)
        if direct is None:metrics.append(dict(category=j,reason=dm.get('reason')));continue
        best=direct.copy();stackmax=None;M=np.vstack((X,N[:4].T));s=np.linalg.svd(M,compute_uv=False)
        if len(s)>=4 and s[-1]/s[0]>=m.GAP:
            P=np.linalg.pinv(M,rcond=1e-12);Pa=P[:,:len(X)];Pn=P[:,len(X):];an=float(np.linalg.norm(Pa,2));nn=float(np.linalg.norm(Pn,2));rf=abs(X@beta-Y);rn=float(np.linalg.norm(N.T@h));obs=eps+rf;den=1-eta*nn
            if den>0:
                T=(an*float(np.linalg.norm(obs))+nn*(eta*float(np.linalg.norm(h))+rn))/den;Wa=d0@Pa;Wn=d0@Pn;bounds=abs(Wa)@obs+np.linalg.norm(Wn,axis=1)*(eta*(np.linalg.norm(h)+T)+rn);stackmax=float(bounds.max());best=np.minimum(best,bounds)
        out[mask]=best;metrics.append(dict(category=j,reason=None,output_bound=float(best.max()),stacked_output_bound=stackmax,**dm))
    return out,dict(reason=None,eta=eta,categories=metrics)

def hybrid(lib,c,rank,x,y,cx,fit_eps,lp=False):
    m=MODULE[rank];Dcells=all_cells(0);A=design(lib,c.fam,x);D=design(lib,c.fam,Dcells);C=design(lib,c.fam,cx);z=x[:,c.axis];dz=Dcells[:,c.axis];cz=cx[:,c.axis];coeff=c.coefficients()
    ib,im=incidence_outputs(m,rank,A,y,z,D,dz,fit_eps,c);final=ib.copy();records=[];mask=0
    for k in range(4):
        ix=z==k;di=dz==k;ci=cz==k;upper=structural_upper(lib,c.fam,Dcells[di]);old=ib[di];lin=None;calspan=None
        if (old>EPS).any():
            # Direct-proof categories also require independent selection-cal
            # rowspace. Values are not used in bound or in dual optimization.
            _,calspan=certify_rows(D[di],C[ci],upper)
            if calspan['ok']:
                lin,meta=dual_bound(A[ix],y[ix]-.5,coeff[k],D[di],upper,fit_eps,lp)
            else:meta=dict(reason='independent selection-cal span insufficient',span=calspan)
            if lin is not None:
                use=lin<old;choice=np.minimum(old,lin);final[di]=choice
                if (use&(old>EPS)).any():mask|=1<<k
        else:meta=dict(reason='incidence already qualifies category')
        records.append(dict(category=k,incidence_max=float(old.max()),direct=meta,cal_span=calspan,hybrid_max=float(final[di].max()),direct_required=bool(mask&(1<<k))))
    return dict(global_output_bound=float(final.max()),uncertainty_ok=bool(np.isfinite(final).all()and(final<=EPS).all()),incidence=im,category_bounds=records,mask=mask,proof='hybrid conditional output bound'if mask else'incidence alone',lp=bool(lp))

def fit_candidate(lib,fam,axis,rank,x,y,cx,cy,fit_eps,lp=False):
    m=MODULE[rank];c,base=m.fit_candidate(lib,fam,0,axis,x,y,cx,cy,fit_eps,dual=True)
    if c is None:return None,{**base,'mask':0}
    if base['global_accepted']:return c,{**base,'mask':0,'proof':'incidence alone'}
    if base.get('fit_max',float('inf'))>fit_eps:return c,{**base,'mask':0,'proof':'declared fit tolerance refusal'}
    t=perf_counter();b=hybrid(lib,c,rank,x,y,cx,fit_eps,lp);ok=b['uncertainty_ok'];return c,{**base,'old_incidence_bound':base.get('bound'),'bound':b,'mask':b['mask'],'global_accepted':ok,'proof':b['proof'],'hybrid_ms':(perf_counter()-t)*1000,'reason':None if ok else'combined finite-output uncertainty exceeds EPS'}

def validate_guard(lib,c,rank,mask,x,y):
    good,meta=MODULE[rank].validate_guard(lib,c,0,x,y)
    if not good:return False,meta
    Dcells=all_cells(0);D=design(lib,c.fam,Dcells);A=design(lib,c.fam,x);records={}
    for k in range(4):
        if mask&(1<<k):
            di=Dcells[:,c.axis]==k;ix=x[:,c.axis]==k;upper=structural_upper(lib,c.fam,Dcells[di]);_,q=certify_rows(D[di],A[ix],upper);records[str(k)]=q
    ok=all(q['ok']for q in records.values());return bool(ok),{**meta,'direct_guard_span':records,'reason':None if ok else'independent guard direct rowspace insufficient'}

def certificate(lib,c,rank,mask,lp,bound,tape,guard_tape):
    old=MODULE[rank].certificate(lib,c,bound,tape,guard_tape)
    return sha256(b'purple-hybrid-category-dual-v1'+bytes((rank,mask,int(lp)))+old).digest()

# Strong same-evidence independent category operator (16 coefficients),
# with the identical actual-measurement global output dual proof. Distinct
# proof class: no assumption of a low-rank shared latent geometry.
from dataclasses import dataclass
@dataclass(frozen=True,slots=True)
class Unrestricted:
    fam:int
    axis:int
    anchors:tuple
    blob:bytes
    fit_eps:float
    def coefficients(self):return np.frombuffer(self.blob,dtype='<f8').reshape(4,4)

def unrestricted_predict(lib,c,x):
    x=np.asarray(x);return .5+np.sum(design(lib,c.fam,x)*c.coefficients()[x[:,c.axis]],axis=1)
def prediction(lib,c,rank,x):return unrestricted_predict(lib,c,x)if rank==3 else MODULE[rank].predict(lib,c,x)
def fit_unrestricted(lib,fam,axis,x,y,cx,cy,fit_eps,lp=False):
    from ..purple_hkb_continuous_adapter_jan01.model import support,tests
    t=perf_counter();Dcells=all_cells(0);A=design(lib,fam,x);D=design(lib,fam,Dcells);C=design(lib,fam,cx);z=x[:,axis];dz=Dcells[:,axis];cz=cx[:,axis];coeff=[];records=[];base=dict(family=fam,axis=axis,fit=len(x),cal=len(cx),params=16,fit_eps=fit_eps,mask=15)
    fs,_=support(x,0,axis,4,True);cs,_=support(cx,0,axis,4)
    if len(x)<16 or len(cx)<16 or not(fs and cs):return None,{**base,'global_accepted':False,'reason':'insufficient unrestricted scope support'}
    for k in range(4):
        ix=z==k;di=dz==k;ci=cz==k;upper=structural_upper(lib,fam,Dcells[di]);basis,fitspan=certify_rows(D[di],A[ix],upper);_,calspan=certify_rows(D[di],C[ci],upper)
        if basis is None or not calspan['ok']:return None,{**base,'global_accepted':False,'reason':'unrestricted category rowspace insufficient','category':k,'fit_span':fitspan,'cal_span':calspan}
        coef=basis.T@np.linalg.lstsq(A[ix]@basis.T,y[ix]-.5,rcond=None)[0];coeff.append(coef)
        b,m=dual_bound(A[ix],y[ix]-.5,coef,D[di],upper,fit_eps,lp);records.append(dict(category=k,direct=m,cal_span=calspan,hybrid_max=float(b.max())if b is not None else float('inf')))
    c=Unrestricted(fam,axis,(),np.asarray(coeff,dtype='<f8').tobytes(),fit_eps);f,_,fe=tests(unrestricted_predict(lib,c,x),y);g,_,ce=tests(unrestricted_predict(lib,c,cx),cy);whole=unrestricted_predict(lib,c,Dcells);legal=bool(np.all((whole>=0)&(whole<=1)))
    if not(f and g and legal):return None,{**base,'global_accepted':False,'reason':'actual unrestricted fit/cal or mixture mismatch','fit_max':fe,'cal_max':ce}
    q=max(v['hybrid_max']for v in records);ok=bool(fe<=fit_eps and q<=EPS);return c,{**base,'global_accepted':ok,'fit_max':fe,'cal_max':ce,'diagnostic':True,'proof':'unrestricted direct output bound','bound':dict(global_output_bound=q,category_bounds=records,uncertainty_ok=q<=EPS,mask=15,lp=bool(lp)),'reason':None if ok else'unrestricted finite-output uncertainty exceeds EPS or fit tolerance','wall_ms':(perf_counter()-t)*1000}
def guard_unrestricted(lib,c,x,y):
    from ..purple_hkb_continuous_adapter_jan01.model import support,tests
    ok,support_meta=support(x,0,c.axis,4);base=dict(guard=len(x),support=support_meta,mask=15)
    if not ok or len(x)<16:return False,{**base,'reason':'unrestricted independent guard support'}
    Dcells=all_cells(0);D=design(lib,c.fam,Dcells);A=design(lib,c.fam,x);records={}
    for k in range(4):
        di=Dcells[:,c.axis]==k;ix=x[:,c.axis]==k;upper=structural_upper(lib,c.fam,Dcells[di]);_,q=certify_rows(D[di],A[ix],upper);records[str(k)]=q
    f,ma,fe=tests(unrestricted_predict(lib,c,x),y);ok=f and all(q['ok']for q in records.values());return bool(ok),{**base,'direct_guard_span':records,'guard_mae':ma,'guard_max':fe,'reason':None if ok else'unrestricted independent guard error/rowspace'}
def cert_unrestricted(lib,c,lp,bound,tape,guard_tape):
    from ..purple_hkb_packed_domains_jan01.domains import slots
    h=sha256(b'purple-direct-unrestricted-v1'+lib.prior_digest(c.fam)+bytes((c.axis,int(lp)))+np.asarray([c.fit_eps,bound],dtype='<f8').tobytes()+c.blob)
    td,_=tape.arrays(8);gd,_=guard_tape.arrays(8)
    for x,y in (td['fit'],td['validate'],gd['validate']):
        m=slots(x)==0;x=x[m];y=y[m]
        for a in (x.astype('<u1').tobytes(),y.astype('<f8').tobytes(),design(lib,c.fam,x).astype('<f8').tobytes()):h.update(len(a).to_bytes(8,'little'));h.update(a)
    h.update(unrestricted_predict(lib,c,all_cells(0)).astype('<f8').tobytes());return h.digest()
