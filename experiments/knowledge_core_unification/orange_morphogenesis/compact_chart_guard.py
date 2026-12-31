"""M111 compact branch-local span certificate.

Store orthonormal rows Q, anchor weights and per-branch source row norm
and residual maxima; no raw training matrix retained. For old source row
x = x Q.T Q + r, Cauchy gives
 |x(w-w_A)| <= ||x|| ||Q(w-w_A)|| + ||r|| ||w-w_A||.
This is a sufficient conservative certificate for the compiled source
rows, not exact full chart proof in floating point. Current owner pin
must be supplied by the caller at each update; no runtime activation.
"""
import math
import torch
from .branch_local_credit import train_branch
from .chart_span_guard import span_inputs

class CompactChartGuard:
    def __init__(self,tree,old_inputs,*,source_pin,protected_prefix=64,basis_inputs=None):
        if type(source_pin)is not str or not source_pin:raise ValueError('current source pin required')
        if not old_inputs or any(x.shape!=(1,tree.d) or not bool(torch.isfinite(x).all()) for x in old_inputs):raise ValueError('old finite source inputs')
        if type(protected_prefix)is not int or not 64<=protected_prefix<tree.d:raise ValueError('bounded immutable afferent prefix')
        self.source_pin=source_pin;self.mask=tree.mask.clone();self.parts=[];self.protected_prefix=protected_prefix
        x=torch.cat(old_inputs).double()
        if basis_inputs is not None:
            if not basis_inputs or any(z.shape!=(1,tree.d) or not bool(torch.isfinite(z).all()) for z in basis_inputs):raise ValueError("qualified analytic basis rows")
            projection_rows=torch.cat(basis_inputs).double()
        else:projection_rows=x
        for k in range(tree.k):
            ix=torch.where((self.mask==k)&(torch.arange(tree.d,device=self.mask.device)>=self.protected_prefix))[0]
            m=x[:,ix];span=projection_rows[:,ix];_,s,vh=torch.linalg.svd(span,full_matrices=False)
            rank=int((s>max(1e-10,float(s.max())*1e-8)).sum()) if s.numel() else 0
            q=vh[:rank].clone().contiguous()
            residual=m-(m@q.T)@q
            xmax=float(torch.linalg.vector_norm(m,dim=1).max())
            rmax=float(torch.linalg.vector_norm(residual,dim=1).max())
            w0=tree.w_syn[k,ix].detach().double().clone()
            self.parts.append((ix,w0,q,xmax,rmax))
    def ranks(self):return [b.shape[0] for _,_,b,_,_ in self.parts]
    def bytes(self):
        return self.mask.numel()*self.mask.element_size()+sum(sum(t.numel()*t.element_size() for t in (ix,w,q))+16 for ix,w,q,_,_ in self.parts)
    def _bound(self,k,w):
        ix,w0,q,xmax,rmax=self.parts[k]
        d=w.double()-w0
        # Both terms bound all source rows, including discarded numerical
        # singular directions. Roundoff margin is external to this float64 estimate.
        return xmax*float(torch.linalg.vector_norm(q@d))+rmax*float(torch.linalg.vector_norm(d))
    @torch.no_grad()
    def step(self,tree,x,target,*,expected_source,eta=.005,max_error=2e-6):
        if expected_source!=self.source_pin:raise ValueError('stale chart guard')
        if not torch.equal(tree.mask,self.mask):raise ValueError('changed native mask')
        if not math.isfinite(max_error) or max_error<=0:raise ValueError('finite positive error budget')
        before=tree.w_syn.clone()
        loss,_=train_branch(tree,x,target,eta=eta);raw=tree.w_syn-before;tree.w_syn=before
        result=before.clone();accepted=0;worst=0.
        for k,(ix,w0,q,_,_) in enumerate(self.parts):
            d=raw[k,ix].double()
            if q.numel():d=d-q.T@(q@d)
            for power in range(10):
                cand=(before[k,ix].double()+d*(.5**power)).to(before.dtype)
                err=self._bound(k,cand)
                if bool((cand.abs()<=3.).all()) and err<=max_error:
                    result[k,ix]=cand;accepted+=int(torch.count_nonzero(cand!=before[k,ix]));worst=max(worst,err);break
        tree.w_syn=result
        return loss,accepted,worst
    def bound(self,tree):
        if not torch.equal(tree.mask,self.mask):raise ValueError('changed native mask')
        return max(self._bound(k,tree.w_syn[k,ix]) for k,(ix,*_) in enumerate(self.parts))

def compact_chart_guard(tree,old_inputs,charts,encode,*,source_pin,amplitude=12.):
    return CompactChartGuard(tree,list(old_inputs)+span_inputs(charts,tree.d-64,encode,dtype=tree.w_syn.dtype,amplitude=amplitude),source_pin=source_pin)

def structural_chart_guard(tree,old_inputs,charts,encode,*,source_pin,amplitude=12.):
    """Compile analytical chart rows at FP64, while bounding actual rounded
    afferents as residuals. Avoid treating FP32 quantization as new domains.
    No truncation of real old physical rows from the certificate.
    """
    exact=span_inputs(charts,tree.d-64,encode,dtype=torch.float64,amplitude=amplitude)
    return CompactChartGuard(tree,list(old_inputs)+exact,source_pin=source_pin,basis_inputs=exact)
