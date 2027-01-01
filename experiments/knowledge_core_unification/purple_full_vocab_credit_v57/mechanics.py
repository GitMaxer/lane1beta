"""Detached fixture exercising actual pinned native rank-one writer, not a live SLL hook."""
import hashlib,json,math,sys
from dataclasses import dataclass
from pathlib import Path
import torch
from ziwago.cortex.spiking_language import _update_projector
EOS=50256;V=50257;ANGLE=.35
EXPECTED_SOURCE='42141f028a6162d6c3c6462a75073b1baee37d12156218cbfd930f5626614ba8'
def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
@dataclass(frozen=True)
class Teacher:
    lease:str
    eventful:bool
    position:int
    target:int
    authorized:bool
    read_sha:str
    score_sha:str
    w_sha:str
    scope:str='detached_fixture'
class Guard:
    def __init__(self):self.used=set()
    def consume(self,r,x,logits,W):
        if not (r.authorized and r.eventful and r.position==0 and 0<=r.target<V and r.target!=EOS and r.scope=='detached_fixture' and r.lease and r.lease not in self.used and
            r.read_sha==digest(x) and r.score_sha==digest(logits) and r.w_sha==digest(W)):
            raise ValueError('denied teacher authority')
        if not torch.equal(logits,x@W):raise ValueError('stale forward')
        if not torch.isfinite(x).all()or not torch.isfinite(logits).all()or not torch.isfinite(W).all():raise ValueError('nonfinite')
        self.used.add(r.lease)
def directions(e,t,r):
    """Rotate CE on the fixed target/EOS coefficient latitude; preserve EOS gain."""
    u=e.double()/e.double().norm()
    v=torch.zeros_like(u);v[t]=2**-.5;v[EOS]=-2**-.5
    alpha=u@v;rest=u-alpha*v;rho=rest.norm()
    if rho<1e-10:raise ValueError('no latitude')
    p=rest/rho
    q=torch.zeros_like(u);q[t]=1.;q[r]=-1.
    z=q-(q@v)*v-(q@p)*p
    if z.norm()<1e-10:raise ValueError('degenerate tangent')
    z=z/z.norm()
    candidate=(alpha*v+rho*(math.cos(ANGLE)*p+math.sin(ANGLE)*z))*e.double().norm()
    # Sham support on unrelated columns, zero-sum; v zero on these columns.
    ids=[i for i in range(1000,1010)if i not in (t,r,EOS)][:4]
    z2=torch.zeros_like(u)
    a=p[ids]
    basis=torch.stack((torch.ones_like(a),a),dim=1)
    Q=torch.linalg.svd(basis,full_matrices=False).U
    rank=int(torch.linalg.matrix_rank(basis));Q=Q[:,:rank]
    s=torch.tensor([1.,-1.,1.,-1.],dtype=torch.float64)
    s=s-Q@(Q.T@s)
    if s.norm()<1e-8:raise ValueError('degenerate sham')
    z2[ids]=s/s.norm()
    sham=(alpha*v+rho*(math.cos(ANGLE)*p+math.sin(ANGLE)*z2))*e.double().norm()
    return candidate.float(),sham.float()
def winner(s):return int(s.argmax())
def margins(scores,t,r):
    z=scores.clone();z[t]=-torch.inf
    return {'winner':winner(scores),'target_EOS':float(scores[t]-scores[EOS]),'target_other':float(scores[t]-scores[r]),'target_global':float(scores[t]-z.max())}
def fixture(case):
    D=8;t=41;r=57;other=99
    W=torch.zeros((D,V),dtype=torch.float32)
    W[0,:]=-2.;W[0,11]=1.8;W[0,EOS]=.4
    W[1,:]=-8.;W[1,t]=1.;W[1,r]=case['rival'];W[1,EOS]=case['eos']-.48;W[1,other]=case['third']
    # Unrelated held older association and held new context, never used for fit.
    W[2,:]=-1.;W[2,12]=1.2
    old=torch.eye(D)[[0,2]]
    x=torch.tensor([.2,1.,.1,0,0,0,0,0]);held=torch.tensor([.2,.7,.1,.3,0,0,0,0])
    logits=x@W
    receipt=Teacher('fixture-'+case['name'],True,0,t,True,digest(x),digest(logits),digest(W))
    return W,x,old,held,logits,receipt
def run_case(case):
    W,x,old,held,logits,receipt=fixture(case);t=receipt.target
    guard=Guard();guard.consume(receipt,x,logits,W)
    # Actual strongest non-EOS, non-target column across full vocabulary.
    zz=logits.clone();zz[[t,EOS]]=-torch.inf;r=winner(zz)
    e=-torch.softmax(logits,dim=0);e[t]+=1
    # Fixed orthonormal old-anchor basis, chosen from independent old fixture.
    xp=x-old.T@(old@x)
    if xp.norm()<1e-8:raise ValueError('no protected-subspace credit')
    # Match all requested norms to unprotected stock.
    xp=xp*(x.norm()/xp.norm())
    cand,sham=directions(e,t,r)
    expected_site_improvement=lambda err:(float(err[t]-err[r]),float(err[t]-err[EOS]))
    basep=expected_site_improvement(e);cp=expected_site_improvement(cand)
    would_admit=bool(logits[r]>logits[t] and cp[0]>basep[0] and cp[1]>=basep[1]-1e-7)
    out={'case':case['name'],'teacher_fixture':True,'pre':margins(logits,t,r),'held_pre':margins(held@W,t,r),'other_rival':r,
         'would_admit_without_sacrificing_EOS_increment':would_admit,'analytic_stock_margin_coefficients':basep,'analytic_candidate_margin_coefficients':cp,'arms':{}}
    stockW=None
    for name,xx,err in (('stock',x,e),('protected_stock',xp,e),('candidate',xp,cand),('angle_sham',xp,sham)):
        ww=W.clone();raw,applied=_update_projector(ww,xx,err,.075,optimizer='sgd')
        change=ww-W
        out['arms'][name]={'requested_norm':raw,'applied_norm':applied,'actual_delta_norm':float(change.norm()),'old_anchor_max_score_drift':float((old@ww-old@W).abs().max()),
                           'post':margins(x@ww,t,r),'held':margins(held@ww,t,r),'error_norm':float(err.norm()),'error_sum':float(err.sum()),
                           'angle':float(torch.acos(torch.clamp((e.double()@err.double())/(e.double().norm()*err.double().norm()),-1,1)))}
    budget=[v['applied_norm'] for v in out['arms'].values()]
    out['relative_applied_norm_spread']=(max(budget)-min(budget))/max(budget)
    if out['relative_applied_norm_spread']>2e-5:raise ValueError('actual path mismatch')
    return out
CASES=({'name':'other_beats_target','rival':1.26,'eos':.82,'third':.65},
       {'name':'EOS_and_other_beat_target','rival':1.24,'eos':1.38,'third':.77},
       {'name':'third_competitor_after_first_rival','rival':1.22,'eos':1.02,'third':1.21},
       {'name':'already_correct_no_admission','rival':.82,'eos':.81,'third':.7})
def run():
    import inspect
    source=Path(inspect.getsourcefile(_update_projector))
    if hashlib.sha256(source.read_bytes()).hexdigest()!=EXPECTED_SOURCE:raise ValueError('native source hash mismatch')
    return {'scope':'detached synthetic W and teacher receipts only, exact pinned native _update_projector called; counterfactual projections not installed','native_source_sha':EXPECTED_SOURCE,'torch':torch.__version__,'cases':[run_case(c)for c in CASES]}
if __name__=='__main__':print(json.dumps(run(),indent=2,allow_nan=False))
