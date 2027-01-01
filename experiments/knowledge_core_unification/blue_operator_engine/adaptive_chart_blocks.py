"""Variable-sized shared unitary charts, discovered from FIT pairs only.

Small experimental reference. FIT commutant/spectral bases and graph merge
search are training costs, not free physical-tick operations. Independent CAL
qualifies a single FIT-selected candidate; no fallback search using CAL.
"""
from __future__ import annotations
from dataclasses import dataclass
from time import perf_counter
import numpy as np
from scipy.linalg import eigh
from .local_unitary import LocalUnitary,_procrustes
from .latent_chart import (LatentChart,_validate_bank,_basis_candidates,_block_mask,
                           _commutator_witness,_commutator)
from .learn_phase import relative_error


def _commutant_bases(dense,seed,attempts,max_rank):
    n=len(dense[0]); lap=np.zeros((n*n,n*n),complex)
    for w in dense:
        adj=np.kron(w,w.conj());lap-=adj+adj.conj().T
    lap.flat[::n*n+1]+=2*len(dense)
    k=min(max_rank,n)
    ev,v=eigh(lap,subset_by_index=(0,k),driver='evr',overwrite_a=True,check_finite=False)
    # Identity eigenmode is always present; choose plausible nontrivial
    # dimensions by FIT eigengaps only. Rank 1 is not an informative chart.
    gaps=np.diff(ev); floor=max(float(np.median(gaps[1:])),1e-10)
    ranked=sorted(range(2,k+1),key=lambda d:(-gaps[d-1]/(ev[d-1]+floor),d))[:4]
    rng=np.random.default_rng(seed+79831); out=[]
    for rank in ranked:
        for attempt in range(attempts):
            c=rng.normal(size=rank)+1j*rng.normal(size=rank)
            h=(v[:,:rank]@c).reshape(n,n); h=(h+h.conj().T)/2
            _,q=np.linalg.eigh(h);out.append((rank,attempt,q))
    return out,ev


def _graph(dense,q):
    rot=tuple(q.conj().T@w@q for w in dense)
    energy=sum(abs(w)**2 for w in rot)/(len(rot)*len(q));energy=energy+energy.T
    np.fill_diagonal(energy,0.)
    return rot,energy


def _partitions(energy,max_block,budget,penalty,mode):
    n=len(energy)
    if mode in (2,4):
        if n%mode or n*mode>budget: return
        # Balanced strong FIT-only greedy partition: greedily seed highest
        # affinity pair, then add strongest remaining mean connections.
        free=set(range(n)); groups=[]
        while free:
            if len(free)==mode:groups.append(tuple(sorted(free)));break
            u,v=max(((i,j)for i in free for j in free if i<j),key=lambda ij:(energy[ij],-ij[0],-ij[1]))
            g=[u,v];free.remove(u);free.remove(v)
            while len(g)<mode:
                k=max(free,key=lambda j:(sum(energy[i,j]for i in g)/len(g),-j))
                g.append(k);free.remove(k)
            groups.append(tuple(sorted(g)))
        yield tuple(sorted(groups));return
    # Record every greedy hierarchy prefix; objective is FIT complexity-
    # penalized leakage. Cost-aware average edge avoids large-block bias.
    groups=[(i,)for i in range(n)]; dof=n
    yield tuple(groups)
    cross=energy.copy();sizes=np.ones(n,dtype=int)
    while True:
        delta=2*sizes[:,None]*sizes[None,:]
        benefit=cross-penalty*delta/n
        valid=(sizes[:,None]+sizes[None,:]<=max_block)&(dof+delta<=budget)&np.triu(np.ones(cross.shape,dtype=bool),1)
        score=np.where(valid,benefit/delta,-np.inf)
        if not np.any(score>0):break
        i,j=np.unravel_index(np.argmax(score),score.shape)
        groups[i]=tuple(sorted(groups[i]+groups[j]));groups.pop(j);dof+=int(delta[i,j]);sizes[i]+=sizes[j]
        cross[i,:]+=cross[j,:];cross[:,i]+=cross[:,j];cross[i,i]=0.
        cross=np.delete(np.delete(cross,j,axis=0),j,axis=1);sizes=np.delete(sizes,j)
        yield tuple(sorted(groups))


def _leak(rot,groups):
    n=len(rot[0]);mask=_block_mask(groups,n)
    return float(sum(np.linalg.norm(w[~mask])**2 for w in rot)/(n*len(rot)))


@dataclass(frozen=True)
class AdaptiveBlockAcquisition:
    model: LatentChart|None
    status: str
    diagnostics: dict


def acquire_variable_chart(fit,cal,*,seed=0,mode='adaptive',max_block=8,operator_budget=192,
                           bank_byte_budget=40000,basis_attempts=8,commutant_attempts=3,
                           min_sv_ratio=1e-8,max_fit_leak=.10,max_cal_error=.35,
                           max_excess_cal_mse=.015,min_commutator=.02,min_alignment=.20):
    start=perf_counter();names,f,c,n=_validate_bank(fit,cal)
    if mode not in ('adaptive',2,4) or not 1<=max_block<=n or operator_budget<n or bank_byte_budget<0 or basis_attempts<1 or commutant_attempts<1:
        raise ValueError('invalid finite chart design budget')
    # Account complex128 basis, complex128 block matrices, each LocalUnitary
    # coordinate buffer int64. Cost converted to an admissible per-op bound.
    budget=min(operator_budget,(bank_byte_budget-16*n*n-8*n*len(names))//(16*len(names)))
    d={'mode':mode,'operator_budget':operator_budget,'bank_byte_budget':bank_byte_budget,'effective_dof_budget':budget}
    def finish(status,model=None):
        d['seconds']=perf_counter()-start;return AdaptiveBlockAcquisition(model,status,d)
    if budget<n or (mode!='adaptive' and (n*mode>budget or mode>max_block)):return finish('budget_refused')
    try:
        dense=[_procrustes(*f[k],min_sv_ratio)[0]for k in names]
        # Independent rank required even for the separate CAL witness.
        cal_dense=[_procrustes(*c[k],min_sv_ratio)[0]for k in names]
    except ValueError:return finish('rank_refused')
    noise=float(np.mean([relative_error(f[k][1],f[k][0]@w)**2 for k,w in zip(names,dense)]))
    # FIT-only variance/complexity tradeoff, fixed before CAL. Average
    # modeled coefficients per coordinate, not hidden block labels.
    penalty=.0035+2*noise/min(len(x)for x,_ in f.values())
    d.update(fit_noise_mse=noise,fit_complexity_penalty=penalty,fit_commutator=_commutator(dense))
    if d['fit_commutator']<min_commutator:return finish('fit_commutative_refused')
    cand=[];best=None
    bases=[('algebra',i,0,q)for i,_,q in _basis_candidates(dense,seed,basis_attempts)]
    extra,ev=_commutant_bases(dense,seed,commutant_attempts,n)
    bases.extend(('commutant',rank,attempt,q)for rank,attempt,q in extra)
    d['commutant_eigenvalues']=ev.tolist()
    for family,i,j,q in bases:
        rot,energy=_graph(dense,q)
        for groups in _partitions(energy,max_block,budget,penalty,mode):
            dof=sum(len(g)**2 for g in groups);leak=_leak(rot,groups)
            obj=leak+penalty*dof/n
            key=(obj,leak,dof,family,i,j,groups)
            cand.append(obj)
            if best is None or key<best[0]:best=(key,q)
    d['fit_candidates']=len(cand)
    if best is None:return finish('no_budget_candidate')
    (obj,leak,dof,family,i,j,groups),q=best
    d.update(fit_objective=obj,fit_leak=leak,local_dof=dof,chosen_family=family,chosen_rank_or_index=i,
             chosen_attempt=j,block_sizes=sorted(map(len,groups)),fit_group_coords=groups)
    if leak>max_fit_leak or all(len(g)==1 for g in groups):return finish('fit_topology_refused')
    # CAL only qualifies the unique best FIT candidate. It never chooses
    # rank, basis, topology, partition or retry.
    cross,align=_commutator_witness(dense,cal_dense)
    d.update(cal_commutator_cross_energy=cross,cal_commutator_alignment=align)
    if cross<min_commutator**2 or align<min_alignment:return finish('cal_commutator_refused')
    rot=tuple(q.conj().T@w@q for w in dense);crot=tuple(q.conj().T@w@q for w in cal_dense)
    mask=_block_mask(groups,n)
    # Independent estimate cross-power distinguishes reproducible outside-
    # block signal from noise in either independently fitted coefficient bank.
    cross_leak=float(np.real(sum(np.vdot(a[~mask],b[~mask])for a,b in zip(rot,crot)))/(len(names)*n))
    d.update(cal_independent_leak=_leak(crot,groups),cal_cross_leak=cross_leak)
    if cross_leak>max_fit_leak:return finish('cal_topology_refused')
    # Independent within-block support witness: maximum spanning-tree
    # bottleneck on cross-estimated interaction energy. A padded block with
    # no supported bridge is not called adaptively discovered. Fixed-size
    # comparators may deliberately pad, so record but do not gate them.
    support=np.real(sum(a*b.conj() for a,b in zip(rot,crot)))/len(names)
    support=(support+support.T)/2
    support_floor=max(.0003,2*noise/np.sqrt(min(len(x)for x,_ in f.values())*min(len(x)for x,_ in c.values())))
    bottlenecks=[]
    for group in groups:
        if len(group)<2:continue
        covered={group[0]};remain=set(group[1:]);lowest=float('inf')
        while remain:
            u,v=max(((i,j)for i in covered for j in remain),key=lambda ij:support[ij]);lowest=min(lowest,float(support[u,v]));covered.add(v);remain.remove(v)
        bottlenecks.append(lowest)
    d.update(cal_bridge_support_floor=float(support_floor),cal_block_bottlenecks=bottlenecks)
    if mode=='adaptive' and min(bottlenecks,default=0)<support_floor:return finish('cal_bridge_refused')

    ops=[];err={};diag={};dense_err={}
    try:
        for k,w in zip(names,dense):
            x,y=f[k];cx,cy=c[k];xx,yy=x@q,y@q
            mats=tuple(_procrustes(xx[:,g],yy[:,g],min_sv_ratio)[0] for g in groups)
            op=LocalUnitary(groups,mats);ops.append(op)
            err[k]=relative_error(cy,op.apply(cx@q)@q.conj().T)
            ds=tuple((j,)for j in range(n));da=LocalUnitary(ds,tuple(_procrustes(xx[:,g],yy[:,g],min_sv_ratio)[0]for g in ds))
            diag[k]=relative_error(cy,da.apply(cx@q)@q.conj().T)
            dense_err[k]=relative_error(cy,cx@w)
    except ValueError:return finish('local_rank_refused')
    d.update(cal_errors=err,cal_diagonal_errors=diag,cal_dense_errors=dense_err)
    if max(err.values())>max_cal_error or max(err[k]**2-dense_err[k]**2 for k in names)>max_excess_cal_mse:return finish('cal_transfer_refused')
    if max(diag[k]-err[k]for k in names)<.01 or _commutator([op.as_dense()for op in ops])<min_commutator:return finish('cal_local_gain_refused')
    model=LatentChart(q,names,tuple(ops))
    if model.parameter_nbytes>bank_byte_budget:raise RuntimeError('internal budget accounting mismatch')
    d.update(chart_bytes=model.parameter_nbytes,dense_bank_bytes=model.dense_reference_nbytes)
    return finish('qualified',model)


@dataclass(frozen=True)
class VariableCompiledPath:
    """Composed variable-block operators; share the chart, pay local cache."""
    chart:LatentChart
    local:LocalUnitary
    @property
    def additional_bytes(self):return self.local.parameter_nbytes
    def apply(self,x,inverse=False):
        return self.chart.from_chart((self.local.inverse()if inverse else self.local).apply(self.chart.to_chart(x)))

    def apply_checked(self,x,inverse=False):
        """One external validation, vectorized local buckets; no per-call
        inverse object allocation. Same stored numeric payload and chart.
        This is a separate optional optimized path, not a bypass of checks.
        """
        x=np.asarray(x)
        if not x.ndim or x.shape[-1]!=self.chart.width or not np.isfinite(x).all():
            raise ValueError('invalid input to chart')
        z=x@self.chart.basis;out=np.empty_like(z)
        for coords,mats in self.local.batches:
            if inverse:mats=mats.conj().swapaxes(-1,-2)
            # Matmul treats axes before coordinate as batch; broadcasting
            # across source rows and block groups has no extra stored maps.
            out[...,coords]=np.matmul(z[...,coords][...,None,:],mats)[...,0,:]
        return out@self.chart.basis.conj().T


def compile_variable_path(chart,path):
    names=tuple(path)
    if not names:raise ValueError('nonempty path required')
    ops=[chart.local[chart.names.index(k)]for k in names]
    mats=[]
    for i,b in enumerate(ops[0].blocks):
        for op in ops[1:]:b=b@op.blocks[i]
        mats.append(b)
    return VariableCompiledPath(chart,LocalUnitary(ops[0].groups,tuple(mats)))
