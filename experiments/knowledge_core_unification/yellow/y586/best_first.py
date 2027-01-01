"""Best-first exact staged arbitration; no physical action authority.
Only stock-specific lower bound 0, refined by actual current stock probe.
Positive tonic can qualify ONLY after actual active preview. Selected
physical commit independently validated by caller as before.
"""
from fractions import Fraction as F
import heapq
from experiments.knowledge_core_unification.yellow.y578.lazy import ident,key


def require(c,m):
    if not c:raise ValueError(m)


def select(specs,probe,active):
    require(len({ident(s) for s in specs})==len(specs),'duplicate exact current candidate')
    q=[];proof=[]
    for i,s in enumerate(specs):
        require(s['subset'] and tuple(s['subset'])==tuple(sorted(set(s['subset']))) and F(*s['mass'])>0 and F(*s['edge_cost'])>=0,'invalid fixed candidate')
        heapq.heappush(q,(key(s,0),i,0,None))
    win=None;best=None
    def accept(s,n,r,kind):
        require(r['status'] in ('qualified','refused'),'actual native result')
        proof.append(dict(id=ident(s),status=kind,qualification=r['status'],bound_tonic=n))
        if r['status']=='qualified':
            require(type(r['cost_tonic']) is int and r['cost_tonic']==n and F(*r['cost_branch'])==F(*s['mass']) and ident(r)==ident(s) and F(*r['edge_cost'])==F(*s['edge_cost']),'actual exact qualifying cost')
            return r
        return None
    while q:
        lb,i,stage,p=heapq.heappop(q);s=specs[i]
        if stage==0:
            p=probe(s)
            if p['status']=='partial_or_missing_refusal':proof.append(dict(id=ident(s),status='stock_probe_refusal'));continue
            require(p['status']=='prepared_full_conditional' and type(p['minimum_units']) is int and p['minimum_units']>=0,'actual current stock comparator required')
            n=p['minimum_units']
            if n==0:
                require(p.get('zero_result') is not None,'actual zero-tonic stock result required')
                win=accept(s,n,p['zero_result'],'stock_result')
                if win:best=lb;break
            else:
                require(p.get('zero_result') is None,'positive tonic not qualified by stock probe')
                proof.append(dict(id=ident(s),status='stock_bound_refined',bound_tonic=n));heapq.heappush(q,(key(s,n),i,1,p))
        else:
            n=p['minimum_units'];require(lb==key(s,n) and n>0,'exact staged bound')
            win=accept(s,n,active(s,p),'active_result')
            if win:best=lb;break
    while q:
        lb,i,stage,p=heapq.heappop(q);s=specs[i]
        require(best is not None and lb>=best,'non-dominated unexecuted candidate')
        proof.append(dict(id=ident(s),status='skip_active_after_stock' if stage else 'skip_stock_and_active',bound_tonic=p['minimum_units'] if stage else 0))
    return win,proof
