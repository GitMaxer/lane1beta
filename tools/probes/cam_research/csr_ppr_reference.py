"""Exact ordered sparse PPR recurrence study. No approximate matrix reduction.

Use resident sorted native rows and their exact scalar ratios. Repeat source
and edge indices in the native traversal order, then unbuffered float64
scatter-add. Preserve first-witness parent and dict insertion order.

Detached trusted, single-thread snapshot reference only. Recompile on any
owner mutation. No runtime hook, authority or persistent index is installed.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from ziwago.organism.trainer_handoff import data_sha256


@dataclass(frozen=True)
class Graph:
    nodes:tuple
    index:dict
    offsets:np.ndarray
    columns:np.ndarray
    ratios:np.ndarray
    dangling:np.ndarray

    @property
    def array_bytes(self):
        return sum(x.nbytes for x in (self.offsets,self.columns,self.ratios,self.dangling))


def compile_rows(nodes,normalized):
    nodes=tuple(sorted(nodes));index={x:i for i,x in enumerate(nodes)}
    if len(nodes)!=len(index) or len(nodes)>32768:
        raise ValueError("Bounded exact ordered PPR node inventory")
    offsets=[0];cols=[];ratios=[];dangling=[]
    for u in nodes:
        row=normalized(u)
        dangling.append(not row)
        if not row:row=[(u,1.)]
        if len(cols)+len(row)>1_000_000:raise ValueError("Bounded native CSR edge inventory")
        for v,w in row:
            if v not in index or not np.isfinite(w) or w<0:raise ValueError("Invalid native normalized CSR row")
            cols.append(index[v]);ratios.append(float(w))
        offsets.append(len(cols))
    arrays=[np.asarray(offsets,dtype=np.int64),np.asarray(cols,dtype=np.int64),np.asarray(ratios,dtype=np.float64),np.asarray(dangling,dtype=bool)]
    for x in arrays:x.flags.writeable=False
    return Graph(nodes,index,*arrays)


def compile_native(dht):
    episode=set(dht.episodes_vsa)
    e=compile_rows(episode,lambda u:dht._ppr_normalized_neighbors(sorted((v,w) for v,w in dht.ppr_adj.get(u,{}).items() if v in episode)))
    concepts=set(dht.concept_adj)
    for row in dht.concept_adj.values():concepts.update(row)
    for names in dht.episode_to_concepts.values():concepts.update(names)
    c=compile_rows(concepts,lambda u:dht._ppr_normalized_neighbors(sorted(dht.concept_adj.get(u,{}).items())))
    if len(e.columns)+len(c.columns)>1_000_000:raise ValueError("Bounded combined native CSR edges")
    return {"episode":e,"concept":c}


def _validate(g,p0,alpha,n_iters,prune):
    if (type(g) is not Graph or not p0 or any(k not in g.index or not np.isfinite(v) or v<0 for k,v in p0.items())
            or not np.isfinite(alpha) or not 0<alpha<1 or type(n_iters) is not int or not 1<=n_iters<=128 or type(prune) is not bool):
        raise ValueError("Invalid exact native CSR propagation")


def propagate(g,p0,alpha,n_iters,*,prune,strategy="first_sort"):
    _validate(g,p0,alpha,n_iters,prune)
    if strategy not in ("first_sort","first_scatter"):raise ValueError("Unknown ordered CSR strategy")
    n=len(g.nodes);seed=np.asarray([g.index[k] for k in p0],dtype=np.int64)
    seed_values=np.asarray(list(p0.values()),dtype=np.float64)
    base=np.asarray([(1.0-alpha)*v for v in p0.values()],dtype=np.float64)
    current=np.zeros(n,dtype=np.float64);current[seed]=seed_values
    present=np.zeros(n,dtype=bool);present[seed]=True
    seed_mask=present.copy()
    parent=np.full(n,-1,dtype=np.int64);parent[seed]=seed
    parent_order=seed.tolist();order=seed.copy();edge_visits=0
    for _ in range(n_iters):
        u=np.flatnonzero(present)
        if prune:u=u[current[u]>=1e-6]
        count=g.offsets[u+1]-g.offsets[u]
        total=int(count.sum());edge_visits+=total
        nxt=np.zeros(n,dtype=np.float64);nxt[seed]=base
        if total:
            if strategy=="first_scatter":
                # Same ordered edge addresses with one repeated index vector,
                # not one source and two offset vectors for every edge.
                ends=np.cumsum(count)
                positions=np.arange(total,dtype=np.int64)
                edges=np.repeat(g.offsets[u]-(ends-count),count)+positions
                targets=g.columns[edges]
                flows=np.repeat(alpha*current[u],count)*g.ratios[edges]
                np.add.at(nxt,targets,flows)
                # First occurrence is the minimum integer edge position for
                # each target. Only distinct first positions need sorting.
                first_by_target=np.full(n,total,dtype=np.int64)
                np.minimum.at(first_by_target,targets,positions)
                first=np.sort(first_by_target[first_by_target<total])
                reached=targets[first]
                if np.any(parent[u]<0):raise RuntimeError("Native parent witness missing")
                new=first[parent[reached]<0]
                parent[targets[new]]=u[np.searchsorted(ends,new,side="right")]
            else:
                sources=np.repeat(u,count)
                row_start=np.repeat(g.offsets[u],count)
                group_start=np.repeat(np.cumsum(count)-count,count)
                edges=row_start+np.arange(total,dtype=np.int64)-group_start
                targets=g.columns[edges]
                flows=(alpha*current[sources])*g.ratios[edges]
                # Do not use sum/bincount/CSR matvec: native Python add order is
                # authoritative and repeated targets must not be buffered.
                np.add.at(nxt,targets,flows)
                _,first=np.unique(targets,return_index=True)
                first=np.sort(first)
                reached=targets[first]
                if np.any(parent[sources]<0):raise RuntimeError("Native parent witness missing")
                new=first[parent[reached]<0]
                parent[targets[new]]=sources[new]
            parent_order.extend(targets[new].tolist())
            order=np.concatenate((seed,reached[~seed_mask[reached]]))
        else:
            order=seed.copy()
        present=np.zeros(n,dtype=bool);present[order]=True
        current=nxt
    scores={g.nodes[i]:float(current[i]) for i in order.tolist()}
    parents={g.nodes[i]:g.nodes[int(parent[i])] for i in parent_order}
    return scores,parents,edge_visits


def scalar_reference(g,p0,alpha,n_iters,*,prune):
    """Independent scalar dict propagation on actual normalized rows."""
    _validate(g,p0,alpha,n_iters,prune)
    scores=dict(p0);parents={k:k for k in p0};edge_visits=0
    for _ in range(n_iters):
        nxt={k:(1.-alpha)*v for k,v in p0.items()}
        for u,pu in sorted(scores.items()):
            if prune and pu<1e-6:continue
            i=g.index[u];start=int(g.offsets[i]);end=int(g.offsets[i+1]);edge_visits+=end-start
            flow=alpha*pu
            if g.dangling[i]:
                nxt[u]=nxt.get(u,0.)+flow
                continue
            for j in range(start,end):
                v=g.nodes[int(g.columns[j])];ratio=float(g.ratios[j])
                nxt[v]=nxt.get(v,0.)+flow*ratio
                if v not in parents and u in parents:parents[v]=u
        scores=nxt
    return scores,parents,edge_visits


def witness_hash(result):
    a,b,n=result
    return data_sha256([list(a.items()),list(b.items()),n])


def exact_witness(actual,reference):
    return witness_hash(actual)==witness_hash(reference)
