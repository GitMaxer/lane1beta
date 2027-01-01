"""Conservative pre-execution work bounds, separate from empirical latency."""
from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
import numpy as np
from .engine import Cost,KnowledgeFrame,chart_cost,chart_compile_key

class BudgetExceeded(ValueError):pass

@dataclass(frozen=True)
class WorkBudget:
    caps:dict
    def __post_init__(self):
        c=dict(self.caps)
        if not c or any(k not in Cost.__dataclass_fields__ or type(v)!=int or v<0 for k,v in c.items()):
            raise ValueError('nonnegative exact counters required')
        object.__setattr__(self,'caps',MappingProxyType(c))
    def require(self,quote):
        excess={k:(getattr(quote,k),cap)for k,cap in self.caps.items()if getattr(quote,k)>cap}
        if excess:raise BudgetExceeded(f'conservative work cap exceeded: {excess}')

def quote(prepared,frame,g,trace=True):
    """Bound all actual Cost counters from source support and static program.

    No evaluation of phase/sketch/learned memory. Conservative after phase
    mixing or cancellation. FFT bins are not butterfly counts. No latency
    or energy guarantee. Additional Python allocations not covered.
    """
    if not isinstance(frame,KnowledgeFrame) or (frame.names,frame.widths)!=(prepared._names,prepared._widths):
        raise ValueError('source signature does not match prepared program')
    g=np.asarray(g,dtype=np.float64);pages=prepared._pages
    if g.shape!=(len(pages),) or not np.isfinite(g).all() or np.any(g<0) or not np.isclose(g.sum(),1,atol=1e-12):
        raise ValueError('nonnegative normalized independent gate required')
    selected=tuple(int(i) for i in np.flatnonzero(g))
    required=sorted(set().union(*(prepared._requirements[i]for i in selected)))
    ns=len(frame.names);sizes=list(frame.widths)+[0]*len(prepared._nodes)
    supports=[int(np.count_nonzero(x))for x in frame.fields().values()]+[0]*len(prepared._nodes)
    cost=Cost()
    for i in required:
        kind,name,backend,order,parents=prepared._nodes[i-ns]
        ds=[sizes[j]for j in parents];s=[supports[j]for j in parents]
        if kind=='phase':
            op=prepared._bank.phases[name];size=2*op.width;sup=min(size,2*s[0])
            cost=cost+Cost(phase_channels=op.width)
        elif kind=='join':
            size=sum(ds);sup=sum(s);cost=cost+Cost(join_terms=size)
        elif kind=='chart':
            chart=prepared._bank.charts[name];path,_=order;size=2*chart.width;sup=size if s[0]else 0
            cost=cost+chart_cost(chart,path,backend,chart_compile_key(name,path,backend)in prepared._chart_compiled)
        elif kind=='unitary':
            op=prepared._bank.unitaries[name];size=2*op.width;sup=size if s[0] else 0
            layers=getattr(op,'operators',(op,))
            cost=cost+Cost(complex_products=sum(a.complex_products for a in layers),complex_additions=sum(a.complex_additions for a in layers))
        elif kind=='sketch':
            op=prepared._bank.sketches[name];size=op.width;sup=min(size,s[0]*s[1])
            products=min(size,s[0])*min(size,s[1]);h=sum(s);sign=h;address=0;fold=0;fft=0;diag=0;scan=0
            if backend=='event':address=products
            elif backend=='dense':products=size**2;fold=size-1
            elif backend=='fft':products=0;fft=size//2+1
            elif backend=='direct':
                products=s[0]*s[1];address=products;diag=h if trace else 0;scan=sum(ds) if not trace else 0
            elif backend=='outer':
                products=ds[0]*ds[1];address=products;sign=sum(ds);diag=h
            elif backend=='auto':
                # Either backend may be selected after hashing; bound both.
                address=products;products=size**2;fold=size-1
            else:raise ValueError('unknown backend')
            cost=cost+Cost(hash_terms=h,products=products,fft_bins=fft,fold_additions=fold,
                           source_sign_terms=sign,pair_address_terms=address,diagnostic_count_terms=diag,support_scan_terms=scan)
        elif kind=='multi':
            op=prepared._bank.multi[name];size=op.width;sup=1
            for v in s:sup=min(size,sup*v)
            k=len(s)-1;h=sum(s);sign=h;addr=fold=fft=0
            if backend=='outer':
                products=1
                for d in ds:products*=d
                if products>2_000_000:raise BudgetExceeded('explicit outer bound exceeds registered cap')
                sign=sum(ds);addr=products
            elif backend=='fft':products=0;fft=k*(size//2+1)
            elif backend=='event':
                # Upper bound post-hash support using input nonzeros.
                # If ordering depends on hashes, bound every possible
                # three-factor order; no estimated cancellation assumed.
                import itertools
                bounds=[min(size,v)for v in s]
                def path_cost(path):
                    a=bounds[path[0]];total=0
                    for j in path[1:]:
                        total+=a*bounds[j];a=min(size,a*bounds[j])
                    return total
                if order is None:products=path_cost(tuple(range(len(s))))
                elif not isinstance(order,str):
                    if sorted(order)!=list(range(len(s))):raise ValueError('invalid multi order')
                    products=path_cost(order)
                elif len(s)<=3:products=max(path_cost(p)for p in itertools.permutations(range(len(s))))
                else:products=k*size**2
                addr=products
            else:
                products=k*size**2
                if backend=='auto':addr=products
                if backend in ('dense','auto'):fold=k*(size-1)
            cost=cost+Cost(hash_terms=h,products=products,fft_bins=fft,fold_additions=fold,source_sign_terms=sign,pair_address_terms=addr)
        else:raise ValueError('unknown node kind')
        sizes[i]=size;supports[i]=sup
    for i in selected:
        page=pages[i];cost=cost+page.preprocessing_cost+Cost(memory_macs=page.memory.size,weight_muls=prepared._d)
    return cost
