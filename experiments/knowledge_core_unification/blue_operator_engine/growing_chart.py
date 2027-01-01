"""Append-only shared geometry: observed new operator may merge old blocks.

Old chart basis and operators are immutable objects. New operators learn in
that fixed chart. Only the routing partition may merge; old applications use
the original numeric blocks, not a numerically refitted/padded copy.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from .latent_chart import LatentChart,_block_mask
from .local_unitary import LocalUnitary,_groups,_procrustes
from .learn_phase import paired,row_keys,relative_error
from .phasors import pack_complex,unpack_real


def _subset_partition(child,parent):
    return all(any(set(a)<=set(b)for b in parent)for a in child)


@dataclass(frozen=True)
class GrowingChart:
    root: LatentChart
    names: tuple[str,...]
    local: tuple[LocalUnitary,...]
    groups: tuple[tuple[int,...],...]
    source_keys: frozenset[str]=frozenset()

    def __post_init__(self):
        if not isinstance(self.root,LatentChart):raise TypeError('root must be a qualified LatentChart')
        names=tuple(self.names);ops=tuple(self.local);g=_groups(self.groups,self.root.width)
        n0=len(self.root.names)
        if len(names)!=len(ops)or len(set(names))!=len(names)or any(not isinstance(k,str)or not k for k in names):raise ValueError('unique named operator required')
        if names[:n0]!=self.root.names or len(ops)<n0 or any(a is not b for a,b in zip(ops[:n0],self.root.local)):raise ValueError('root operators must be original immutable instances')
        if any(not isinstance(op,LocalUnitary)or op.width!=self.root.width or not _subset_partition(op.groups,g)for op in ops):raise ValueError('operators must be contained in shared coarsened partition')
        object.__setattr__(self,'names',names);object.__setattr__(self,'local',ops);object.__setattr__(self,'groups',g);object.__setattr__(self,'source_keys',frozenset(self.source_keys))

    @classmethod
    def from_chart(cls,chart,source_keys=()):
        return cls(chart,chart.names,chart.local,chart.local[0].groups,frozenset(source_keys))
    @property
    def basis(self):return self.root.basis
    @property
    def width(self):return self.root.width
    @property
    def parameter_nbytes(self):
        # Numeric payload, shared basis once; Python metadata and source keys
        # excluded. Global routing topology int64 coordinates included.
        return self.basis.nbytes+sum(op.parameter_nbytes for op in self.local)+self.width*8
    @property
    def provenance_digest_bytes(self):
        return 32*len(self.source_keys)  # compact binary SHA-256 payload; Python overhead excluded
    @property
    def dense_reference_nbytes(self):return len(self.names)*self.width**2*16
    def dense_equivalent(self,name):
        return self.basis@self.local[self.names.index(name)].as_dense()@self.basis.conj().T
    def apply_path(self,x,path,inverse=False):
        names=tuple(path)
        if not names:raise ValueError('nonempty path required')
        ops=tuple(self.local[self.names.index(k)]for k in names)
        z=self.root.to_chart(x)
        if inverse:
            for op in ops[::-1]:z=op.inverse().apply(z)
        else:
            for op in ops:z=op.apply(z)
        return self.root.from_chart(z)
    def apply_real(self,x,path,inverse=False):return pack_complex(self.apply_path(unpack_real(x),path,inverse))
    def products(self,path):
        p=tuple(path)
        if not p:raise ValueError('nonempty path required')
        return 2*self.width**2+sum(self.local[self.names.index(k)].dof for k in p)
    def lift(self,name):
        """Explicit block-diagonal copy on current grouping, for compilation
        only. Exact dense local coefficients, but execution arithmetic may
        differ. Original operator remains authoritative and preserved.
        """
        op=self.local[self.names.index(name)];blocks=[]
        for g in self.groups:
            ix={v:i for i,v in enumerate(g)}; mat=np.zeros((len(g),len(g)),complex)
            for ids,b in zip(op.groups,op.blocks):
                if set(ids)<=set(g):
                    local=[ix[v]for v in ids];mat[np.ix_(local,local)]=b
            blocks.append(mat)
        return LocalUnitary(self.groups,tuple(blocks))


@dataclass(frozen=True)
class GrownAcquisition:
    chart: GrowingChart
    status: str
    diagnostics: dict
    @property
    def accepted(self):return self.status=='qualified'


def _merge_candidates(energy,groups,max_block,budget,penalty):
    groups=list(groups);sizes=np.array(list(map(len,groups)));dof=int(sizes@sizes);n=len(energy)
    if dof>budget or max(sizes)>max_block:return
    cross=np.array([[float(energy[np.ix_(g,h)].sum()) if i!=j else 0. for j,h in enumerate(groups)]for i,g in enumerate(groups)])
    yield tuple(groups)
    while True:
        delta=2*sizes[:,None]*sizes[None,:];benefit=cross-penalty*delta/n
        valid=(sizes[:,None]+sizes[None,:]<=max_block)&(dof+delta<=budget)&np.triu(np.ones(cross.shape,dtype=bool),1)
        score=np.where(valid,benefit/delta,-np.inf)
        if not np.any(score>0):break
        i,j=np.unravel_index(np.argmax(score),score.shape);groups[i]=tuple(sorted(groups[i]+groups[j]));groups.pop(j);dof+=int(delta[i,j]);sizes[i]+=sizes[j]
        cross[i,:]+=cross[j,:];cross[:,i]+=cross[:,j];cross[i,i]=0.;cross=np.delete(np.delete(cross,j,axis=0),j,axis=1);sizes=np.delete(sizes,j)
        yield tuple(sorted(groups))


def _fit_op(x,y,groups,min_sv_ratio):return LocalUnitary(groups,tuple(_procrustes(x[:,g],y[:,g],min_sv_ratio)[0]for g in groups))


def acquire_growth(chart,name,fit,cal,*,operator_budget=192,bank_byte_budget=40000,max_block=8,min_sv_ratio=1e-8,
                   max_fit_leak=.10,max_cal_error=.35,max_excess_cal_mse=.015,min_bridge_gain=.005):
    start=perf_counter()
    if not isinstance(chart,GrowingChart) or not isinstance(name,str) or not name or name in chart.names:raise ValueError('new unique operator required')
    if any(not isinstance(v,int)or isinstance(v,bool)or v<1 for v in (operator_budget,bank_byte_budget,max_block)):raise ValueError('finite positive integer budget required')
    thresholds=(min_sv_ratio,max_fit_leak,max_cal_error,max_excess_cal_mse,min_bridge_gain)
    if not np.isfinite(thresholds).all() or min(thresholds)<0:raise ValueError('finite nonnegative thresholds required')
    x,y=paired(*fit);cx,cy=paired(*cal);n=chart.width
    if x.shape[1]!=n or cx.shape[1]!=n:raise ValueError('same chart width required')
    fk,ck=row_keys(x),row_keys(cx);newkeys=set(fk)|set(ck)
    if len(set(fk))!=len(fk)or len(set(ck))!=len(ck)or set(fk)&set(ck)or newkeys&chart.source_keys:raise ValueError('duplicate or reused source rows')
    d={'prior_groups':chart.groups,'byte_budget':bank_byte_budget,'operator_budget':operator_budget,'max_block':max_block,'prior_bank_bytes':chart.parameter_nbytes}
    def finish(status,result=chart):
        d['seconds']=perf_counter()-start;return GrownAcquisition(result,status,d)
    # New operator stores only the selected constrained blocks, not full
    # padded lifts of old operators. Existing basis and routing already paid.
    budget=min(operator_budget,(bank_byte_budget-chart.parameter_nbytes-n*8)//16)
    d['effective_new_dof_budget']=budget
    if budget<sum(len(g)**2 for g in chart.groups)or max(map(len,chart.groups))>max_block:return finish('budget_refused')
    xx,yy=chart.root.to_chart(x),chart.root.to_chart(y);cxx,cyy=chart.root.to_chart(cx),chart.root.to_chart(cy)
    try:w,_=_procrustes(xx,yy,min_sv_ratio);wc,_=_procrustes(cxx,cyy,min_sv_ratio)
    except ValueError:return finish('rank_refused')
    fit_noise=relative_error(yy,xx@w)**2;penalty=.0035+2*fit_noise/len(xx)
    energy=(abs(w)**2+abs(w.T)**2)/n;np.fill_diagonal(energy,0.)
    best=None
    for g in _merge_candidates(energy,chart.groups,max_block,budget,penalty):
        dof=sum(len(a)**2 for a in g);mask=_block_mask(g,n);leak=float(np.linalg.norm(w[~mask])**2/n)
        key=(leak+penalty*dof/n,leak,dof,g)
        if best is None or key<best:best=key
    if best is None:return finish('no_budget_candidate')
    obj,leak,dof,groups=best;groups=tuple(groups)
    d.update(fit_objective=obj,fit_leak=leak,fit_noise_mse=fit_noise,fit_complexity_penalty=penalty,proposed_groups=groups,new_dof=dof,merge_count=len(chart.groups)-len(groups))
    if leak>max_fit_leak:return finish('fit_topology_refused')
    # Independent CAL cannot change topology. Cross-power verifies actual
    # bridges between pre-existing blocks, not merely a large merged block.
    mask=_block_mask(groups,n);cross_leak=float(np.real(np.vdot(w[~mask],wc[~mask]))/n);d['cal_cross_leak']=cross_leak
    if cross_leak>max_fit_leak:return finish('cal_topology_refused')
    support=(np.real(w*wc.conj())+np.real(w.T*wc.T.conj()))/2
    floor=max(.0003,2*fit_noise/np.sqrt(len(xx)*len(cxx)));d['bridge_floor']=float(floor)
    bridges=[]
    for g in groups:
        old=[a for a in chart.groups if set(a)<=set(g)]
        if len(old)<2:continue
        covered={0};remain=set(range(1,len(old)));low=float('inf');edges=[]
        while remain:
            opts=[(float(support[np.ix_(old[i],old[j])].mean()),i,j)for i in covered for j in remain]
            val,i,j=max(opts);covered.add(j);remain.remove(j);low=min(low,val);edges.append((i,j,val))
        bridges.append({'within':g,'prior_groups':old,'minimum_cross_support':low,'tree':edges})
    d['bridge_witnesses']=bridges
    if any(a['minimum_cross_support']<floor for a in bridges):return finish('cal_bridge_refused')
    try:
        op=_fit_op(xx,yy,groups,min_sv_ratio)
        fixed=_fit_op(xx,yy,chart.groups,min_sv_ratio)
    except ValueError:return finish('local_rank_refused')
    error=relative_error(cyy,op.apply(cxx));fixed_err=relative_error(cyy,fixed.apply(cxx));dense_err=relative_error(cyy,cxx@w)
    d.update(cal_error=error,cal_fixed_error=fixed_err,cal_dense_error=dense_err)
    if error>max_cal_error or error**2-dense_err**2>max_excess_cal_mse:return finish('cal_transfer_refused')
    if bridges and fixed_err-error<min_bridge_gain:return finish('cal_merge_gain_refused')
    result=GrowingChart(chart.root,chart.names+(name,),chart.local+(op,),groups,chart.source_keys|newkeys)
    if result.parameter_nbytes>bank_byte_budget or not _subset_partition(chart.groups,result.groups):raise RuntimeError('internal growth invariant')
    # Require exact protected coefficient map and basis, not merely near
    # held outputs. Explicit lifting is verified even for old extensions.
    if result.basis is not chart.basis or any(a is not b for a,b in zip(chart.local,result.local)):
        raise RuntimeError('protected operators rewritten')
    if any(not np.array_equal(result.lift(k).as_dense(),old.as_dense())for k,old in zip(chart.names,chart.local)):
        raise RuntimeError('block-diagonal lift changes protected operator')
    d.update(new_bank_bytes=result.parameter_nbytes,dense_bank_bytes=result.dense_reference_nbytes,protected_operators=len(chart.local),provenance_digest_bytes=result.provenance_digest_bytes)
    return finish('qualified',result)


@dataclass(frozen=True)
class GrownCompiledPath:
    chart: GrowingChart
    local: LocalUnitary
    @property
    def additional_bytes(self):return self.local.parameter_nbytes
    def apply(self,x,inverse=False):return self.chart.root.from_chart((self.local.inverse()if inverse else self.local).apply(self.chart.root.to_chart(x)))


def compile_grown_path(chart,path):
    path=tuple(path)
    if not path:raise ValueError('nonempty path required')
    ops=[chart.lift(k)for k in path];mat=[]
    for i,b in enumerate(ops[0].blocks):
        for op in ops[1:]:b=b@op.blocks[i]
        mat.append(b)
    return GrownCompiledPath(chart,LocalUnitary(chart.groups,tuple(mat)))
