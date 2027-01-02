"""Controlled HKB current source fixture for explicit shared role-batch tests."""
from dataclasses import replace
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .role_refinement import RoleBlock

def world_batch(seed=23003,n=12,nq=4,B=3):
    rng=np.random.default_rng(seed);labels=LABELS[:3];ids=tuple(f'c{i}'for i in range(n));queries=tuple(f'q{i}'for i in range(nq));names=(*ids,*queries)
    contexts=tuple(f'view{j}'for j in range(B));b=KnowledgeBody(f'g56-{seed}',(*names,*(f'{c}:{k}'for c in contexts for k in names)),{'loc':('observer','object')})
    centers=rng.integers(0,n,size=nq);common=[];qreq=[]
    for c in contexts:
        x=rng.uniform(-.17,.17,(n,6));q=x[centers]+rng.uniform(-.005,.005,(nq,6));ps=[]
        for k,coord in zip(names,np.vstack((x,q)),strict=True):
            for g in range(2):
                b.write(witness(c,f'{c}:{k}',k,coord,f'{c}:{k}:{g}',labels=labels,source=f'{c}:{k}:{g}'))
            p=packet(c,f'{c}:{k}');f=b.read(p);ps.append(FacetRequest(f.anchor,f.identity,p))
        common.append(tuple(ps[:n]));qreq.append(tuple(ps[n:]))
    plans=[]
    for i in range(nq):
        blocks=[]
        for j,c in enumerate(contexts):
            req=qreq[j][i];cands=common[j];spec=RegionSpec(c,'scope',c,1,labels,(req.packet,*(r.packet for r in cands)))
            blocks.append(RoleBlock(spec,req,cands,(1.,)*len(labels)))
        plans.append(tuple(blocks))
    return b,tuple(plans),tuple(centers.tolist())
