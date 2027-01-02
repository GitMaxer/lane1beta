"""Actual typed source phase rank; full generated coordinates oracle."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_phase_image import PhaseBasis
from .current_phase_ranking import observed_phase_ranking
from .current_facet_scope import _CurrentFacetScope
from .phase_arc_geometry import TAU

def run():
    rows=[]
    for seed in (26101,26107,26111):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            for regime in ('full','partial'):
                names=('q',*(f'c{i}'for i in range(16)))
                b=KnowledgeBody(f'g89-{seed}-{d}-{regime}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[];points=[]
                for i,k in enumerate(names):
                    p=rng.dirichlet([1,1,1],size=d);points.append(p);point=p@_SIMPLEX
                    keep=np.arange(d)if i==0 or regime=='full'or i%2==0 else np.flatnonzero(rng.random(d)>.25)
                    if not len(keep):keep=np.array([0])
                    for j in range(2):b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{j}',labels=tuple(LABELS[jj]for jj in keep),source=f'{k}:{j}'))
                    pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
                s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();ns=b._owner.namespace
                for planes in (32,128):
                    basis=PhaseBasis(rng.normal(size=(planes,2*d))*.25/np.sqrt(d),np.zeros(planes))
                    full=np.stack([(p@_SIMPLEX).ravel()for p in points]);phase=np.remainder(full@basis.matrix.T*1.5,1.)
                    scores=np.mean(np.cos(TAU*(phase[1:]-phase[0])),axis=-1);truth=tuple(np.lexsort((np.arange(16),-scores))[:5])
                    kw=dict(namespace=ns,spec=s,query=refs[0],candidates=tuple(refs[1:]),basis=basis,ratio=(3,2),k=5)
                    # Direct strong control actual source reads, exact score only where fully observed.
                    t=perf_counter();scope=_CurrentFacetScope(b,ns,s,(refs[0],),tuple(refs[1:]),17);q,why,_=scope.current(refs[0]);assert why is None
                    qp=np.remainder((basis.matrix@(q@_SIMPLEX).ravel())*1.5,1.);known=[]
                    for i,r in enumerate(refs[1:]):
                        v,why,_=scope.current(r);assert why is None
                        if np.isfinite(v).all():known.append((i,float(np.mean(np.cos(TAU*(qp-np.remainder((basis.matrix@(v@_SIMPLEX).ravel())*1.5,1.)))))))
                    dt=(perf_counter()-t)*1000
                    if regime=='full':assert tuple(i for i,_ in sorted(known,key=lambda x:(-x[1],x[0]))[:5])==truth
                    rows.append(dict(seed=seed,facets=d,planes=planes,regime=regime,depth=0,mode='direct',possible=16,prefix=5 if regime=='full'else 0,exact_topk=int(regime=='full'),exact_evals=len(known),source_calls=scope.source_calls,source_bytes=scope.source_bytes,coordinate_bytes=0,ms=dt))
                    for depth in (3,6):
                        for refine in (False,True):
                            t=perf_counter();r=observed_phase_ranking(b,**kw,depths=np.full(d,depth),refine_exact=refine);dt=(perf_counter()-t)*1000
                            assert set(truth)<=set(r.possible) and r.certified_prefix==truth[:len(r.certified_prefix)] and (not r.exact_topk or r.exact_topk==truth)and b.dumps()==raw
                            assert r.source_calls==scope.source_calls and r.source_bytes==scope.source_bytes
                            rows.append(dict(seed=seed,facets=d,planes=planes,regime=regime,depth=depth,mode='refine'if refine else 'cell',possible=len(r.possible),prefix=len(r.certified_prefix),exact_topk=int(bool(r.exact_topk)),exact_evals=r.exact_score_evals,source_calls=r.source_calls,source_bytes=r.source_bytes,coordinate_bytes=r.coordinate_wire_bytes,ms=dt))
    return dict(rows=rows,caveat='Actual typed HKB explicit source, generated observations, full hidden oracle used only to check pruning/prefix. Direct exact control only fully observed. Same source reads, local exact score counts/CPU. No graph/native/semantic authority.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
