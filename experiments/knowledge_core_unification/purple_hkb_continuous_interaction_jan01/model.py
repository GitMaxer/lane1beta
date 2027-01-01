"""Typed continuous two-axis interaction adapter on a pinned TT prior.
Linear identifiable typed feature design; no latent target/held labels in
feature basis. Non-authoritative alpha hypotheses only.
"""
from hashlib import sha256
from itertools import combinations,product
import math
import numpy as np
from ..purple_hkb_deep_law_jan01.models import SHAPE
from ..purple_hkb_mixed_transfer_jan01.gate import EPS,DELTA
from ..purple_hkb_boolean_route_jan01.lookup import design as base_design
from ..purple_hkb_triple_route_jan01.scope import certify_rows,fit_cells
from ..purple_hkb_triple_route_jan01.routes import WHOLE,all_cells,full_support,mask_for
# W26 single-axis features remain strong direct controls. Compact pair
# code stores two typed axes; basis choices and interaction structure are
# independently target-fit/cal-selected, never hidden generator metadata.
from ..purple_hkb_continuous_adapter_jan01.model import features as one_features,SINGLE,TYPED,UNRESTRICTED,NAMES as ONE_NAMES
AXES=(2,3,4,5);PAIR_AXES=tuple(combinations(AXES,2))
def pair_code(a,b):return a|(b<<3)
def axes_of(code):return (code&7,code>>3) if code>=16 else (()if code==7 else(code,))
def pair_kind(combo,mode):return 16+combo*3+mode
PAIR=tuple((pair_code(a,b),pair_kind(c,m))for a,b in PAIR_AXES for c in range(4)for m in range(3))
ADD=tuple((a,k)for a,k in PAIR if(k-16)%3==1)
PAIR_UNRESTRICTED=tuple((pair_code(a,b),32)for a,b in PAIR_AXES)
NAMES={**ONE_NAMES,32:'unrestricted-pair'}
for c in range(4):
    for m in range(3):NAMES[pair_kind(c,m)]=('ordinal'if c//2==0 else'PC1')+'×'+('ordinal'if c%2==0 else'PC1')+'-'+('product'if m==0 else'additive'if m==1 else'full-interaction')
VERSION=b'purple-continuous-interaction-v1:exact-cartesian:phase-joint:eps1e-6'

def features(lib,fam,axis,kind):
    if kind<16:return one_features(lib,fam,axis,kind)
    a,b=axes_of(axis);require_pair=(a,b)in PAIR_AXES
    if not require_pair:raise ValueError('unregistered pair')
    if kind==32:return np.eye(SHAPE[a]*SHAPE[b])
    if not 16<=kind<28:raise ValueError('unregistered pair basis')
    combo,mode=divmod(kind-16,3);fa=one_features(lib,fam,a,1 if combo//2==0 else 2)[:,1];fb=one_features(lib,fam,b,1 if combo%2==0 else 2)[:,1]
    aa=np.repeat(fa,len(fb));bb=np.tile(fb,len(fa));one=np.ones(len(aa))
    return np.column_stack((one,aa*bb))if mode==0 else np.column_stack((one,aa,bb))if mode==1 else np.column_stack((one,aa,bb,aa*bb))

def design(lib,fam,axis,kind,x):
    x=np.asarray(x,dtype=int).reshape(-1,6);A=base_design(lib,fam,x);phi=features(lib,fam,axis,kind)
    if (axis,kind)==SINGLE:f=np.ones((len(x),1))
    elif kind<16:f=phi[x[:,axis]]
    else:
        a,b=axes_of(axis);f=phi[x[:,a]*SHAPE[b]+x[:,b]]
    return np.einsum('ni,nj->nij',f,A).reshape(len(x),4*phi.shape[1])
def upper(lib,fam,axis,kind,cells):
    p=features(lib,fam,axis,kind).shape[1]
    core=lib.base(fam).arrays()[lib.axis(fam)]
    assert lib.axis(fam)==1 and core.shape[0]*core.shape[2]==4
    left=len({tuple(z[:1])for z in cells});right=len({tuple(z[2:])for z in cells})
    return min(core.shape[0],left)*min(core.shape[2]*p,right)
def support(x,i,axis,kind,fit=False):
    x=np.asarray(x,dtype=int).reshape(-1,6);cells=all_cells(i,WHOLE,0)
    if (axis,kind)==SINGLE:
        ok=len(x)>0 if fit else full_support(x,i,WHOLE,0)
        return bool(ok),dict(marginal=bool(ok),typed_categories=True,phase_joint=True)
    axes=axes_of(axis)
    cats=all(set(map(int,x[:,k]))==set(map(int,cells[:,k]))for k in axes)
    expected={tuple(int(z[k])for k in (0,)+axes)for z in cells};observed={tuple(int(z[k])for k in (0,)+axes)for z in x};joint=expected==observed
    marginal=bool(len(x)>0 and full_support(x,i,WHOLE,0))
    return bool(cats and (fit or marginal and joint)),dict(marginal=marginal,typed_categories=bool(cats),phase_joint=bool(joint),missing_phase_joint=sorted(expected-observed))
def values(lib,fam,axis,kind,blob,x):
    A=design(lib,fam,axis,kind,x);coef=np.frombuffer(blob,dtype='<f8')
    if A.shape[1]!=len(coef):raise ValueError('typed coefficient shape')
    return .5+A@coef
def tests(pred,y):
    if not np.all(np.isfinite(pred))or np.any(pred<0)or np.any(pred>1):return False,None,None
    e=np.abs(pred-y);return bool(np.isfinite(e).all()and e.max()<=EPS),float(e.mean()),float(e.max())

def fit(lib,fam,i,axis,kind,x,y,cx,cy,work_cap,screen=True):
    if not lib.current(fam):return None,dict(ok=False,reason='source prior stale',work=0)
    cells=all_cells(i,WHOLE,0)
    try:phi=features(lib,fam,axis,kind);p=4*phi.shape[1]
    except (ValueError,np.linalg.LinAlgError):return None,dict(ok=False,reason='source feature unavailable',work=0)
    common=dict(fit=len(x),cal=len(cx),params=p,basis=NAMES[kind],axis=axis)
    fs,sm=support(x,i,axis,kind,True);cs,cm=support(cx,i,axis,kind)
    common.update(fit_support=sm,cal_support=cm)
    if len(x)<max(8,p)or len(cx)<max(12,p)or not fs or not cs:return None,{**common,'ok':False,'reason':'insufficient typed fit/cal support','work':0}
    if not np.all(mask_for(x,i,WHOLE,0))or not np.all(mask_for(cx,i,WHOLE,0)):return None,{**common,'ok':False,'reason':'out-of-scope coordinates','work':0}
    A=design(lib,fam,axis,kind,x);C=design(lib,fam,axis,kind,cx);screen_work=0
    if screen:
        # Necessary joint observed SSE lower bound, not a tentative
        # coefficient admission and not a max-error heuristic. If some
        # coefficient has every fit+cal error <=EPS then its total SSE
        # <=N*EPS^2; stable full-rank least squares cannot exceed that
        # optimum. Ambiguous design skips screening; final independent
        # scope proof and fit-only coefficient unchanged.
        screen_work=int(2*(len(A)+len(C))*p*p)
        if screen_work>work_cap:return None,{**common,'ok':False,'reason':'screen work cap','work':0}
        J=np.vstack((A,C));Y=np.concatenate((y,cy))-.5;s=np.linalg.svd(J,compute_uv=False)
        if len(s)==p and s[0]>0 and s[-1]/s[0]>=1e-4:
            z=np.linalg.lstsq(J,Y,rcond=None)[0];e=J@z-Y;rss=float(e@e);bound=len(Y)*EPS**2*1.0001+1e-20
            common.update(screen_sse=rss,screen_bound=bound)
            if rss>bound:return None,{**common,'ok':False,'reason':'necessary joint observed SSE lower bound','work':screen_work,'screen_work':screen_work}
    work=screen_work+int((2*len(cells)+len(x)+len(cx))*p*p+len(x)*p*p)
    if work>work_cap:return None,{**common,'ok':False,'reason':'scope proof work cap','work':screen_work,'screen_work':screen_work}
    D=design(lib,fam,axis,kind,cells)
    u=upper(lib,fam,axis,kind,cells);base,fm=certify_rows(D,A,u);calbase,cm=certify_rows(D,C,u)
    common.update(fit_span=fm,cal_span=cm,structural_upper=u,work=work,screen_work=screen_work)
    if base is None or calbase is None:return None,{**common,'ok':False,'reason':'typed rowspace insufficient/ambiguous'}
    coef=base.T@np.linalg.lstsq(A@base.T,y-.5,rcond=None)[0];blob=np.asarray(coef,dtype='<f8').tobytes()
    f,ma,fe=tests(values(lib,fam,axis,kind,blob,x),y);c,ca,ce=tests(values(lib,fam,axis,kind,blob,cx),cy)
    # Whole allowed categorical domain must remain a legal mixture; don't
    # clip or silently substitute an invalid learned operator.
    whole=values(lib,fam,axis,kind,blob,cells);ok=f and c and bool(np.isfinite(whole).all()and np.all((whole>=0)&(whole<=1)))
    return blob if ok else None,{**common,'ok':ok,'fit_mae':ma,'fit_max':fe,'cal_mae':ca,'cal_max':ce,'coefficient_norm':float(np.linalg.norm(coef)),'reason':None if ok else'observed typed mismatch or invalid mixture'}

def guard(lib,fam,i,axis,kind,blob,x,y):
    cells=all_cells(i,WHOLE,0);p=len(blob)//8;sup,sm=support(x,i,axis,kind);common=dict(guard=len(x),guard_support=sm,params=p)
    if len(x)<max(12,p)or not sup:return False,{**common,'reason':'insufficient independent typed guard support','work':0}
    D=design(lib,fam,axis,kind,cells);A=design(lib,fam,axis,kind,x);basis,m=certify_rows(D,A,upper(lib,fam,axis,kind,cells))
    common.update(guard_span=m,work=int((len(cells)+len(x))*p*p))
    if basis is None:return False,{**common,'reason':'independent typed guard rowspace'}
    pred=values(lib,fam,axis,kind,blob,x);ok,ma,e=tests(pred,y);rank=int(math.ceil((len(x)+1)*(1-DELTA)));q=float(np.sort(np.abs(pred-y))[rank-1])if 0<rank<=len(x)else float('inf')
    good=bool(ok and q<=EPS)
    return good,{**common,'guard_mae':ma,'guard_max':e,'q':max(e,q)if good else (float(q)if np.isfinite(q)else None),'reason':None if good else'independent typed guard mismatch'}

def certificate(lib,fam,i,axis,kind,blob,tape,guard_tape):
    cells=all_cells(i,WHOLE,0);x=fit_cells(tape,i,WHOLE,0);c=fit_cells(tape,i,WHOLE,0,'validate');g=fit_cells(guard_tape,i,WHOLE,0,'validate')
    h=sha256(VERSION+lib.prior_digest(fam)+bytes((i,axis,kind,upper(lib,fam,axis,kind,cells))))
    for a in (features(lib,fam,axis,kind).astype('<f8').tobytes(),cells.astype('<u1').tobytes(),design(lib,fam,axis,kind,cells).astype('<f8').tobytes(),
              x.astype('<u1').tobytes(),design(lib,fam,axis,kind,x).astype('<f8').tobytes(),c.astype('<u1').tobytes(),design(lib,fam,axis,kind,c).astype('<f8').tobytes(),
              g.astype('<u1').tobytes(),design(lib,fam,axis,kind,g).astype('<f8').tobytes(),blob,values(lib,fam,axis,kind,blob,cells).astype('<f8').tobytes()):
        h.update(len(a).to_bytes(8,'little'));h.update(a)
    return h.digest()
