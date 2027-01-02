"""Actual typed current source phase expression, constructed source oracle."""
import json
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_phase_image import PhaseBasis
from .current_phase_expression import PhaseSourceAtom,issue_current_phase_expression,verify_current_phase_expression
from .phase_arc_geometry import TAU
from dataclasses import replace

def run():
    rows=[]
    for seed in (25921,25923,25929):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'{role}{i}'for i in range(8)for role in ('q','c','ctx','copy'))
            b=KnowledgeBody(f'g87-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs={};points={}
            for i in range(8):
                ctx=rng.dirichlet([1,1,1],size=d)
                for role in ('q','c','ctx','copy'):
                    k=f'{role}{i}';p=ctx.copy()if role in ('ctx','copy')else rng.dirichlet([1,1,1],size=d)
                    points[k]=p;point=p@_SIMPLEX
                    keep=np.arange(d)if role in ('ctx','copy')or i%2==0 else np.flatnonzero(rng.random(d)>.25)
                    if not len(keep):keep=np.array([0])
                    for j in range(2):b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{j}',labels=tuple(LABELS[jj]for jj in keep),source=f'{k}:{j}'))
                    pk=packet('target',f'src:{k}');f=b.read(pk);refs[k]=FacetRequest(f.anchor,f.identity,pk)
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs.values()));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for planes in (32,128):
                basis=PhaseBasis(rng.normal(size=(planes,2*d))*.25/np.sqrt(d),np.zeros(planes))
                for depth in (3,6,12):
                    for case in ('shared','distinct','direct'):
                        out=dict(seed=seed,facets=d,planes=planes,depth=depth,case=case,n=0,source_calls=0,source_bytes=0,coordinate_bytes=0,logical_bits=0,independent_width=0.,shared_width=0.,independent_strict=0,shared_strict=0,ms=0.)
                        for i in range(8):
                            dep=(depth,)*d
                            q=PhaseSourceAtom('q',refs[f'q{i}'],dep);c=PhaseSourceAtom('c',refs[f'c{i}'],dep)
                            ctx=PhaseSourceAtom('context',refs[f'ctx{i}'],dep)
                            other=PhaseSourceAtom('other',replace(refs[f'ctx{i}'],packet=b' '+refs[f'ctx{i}'].packet+b' ')if case=='shared'else refs[f'copy{i}'],dep)
                            atoms=(q,c)if case=='direct'else (q,c,ctx,other)
                            qt=(('q',1),)if case=='direct'else (('q',1),('context',1))
                            ct=(('c',1),)if case=='direct'else (('c',1),('other',1))
                            kw=dict(namespace=b._owner.namespace,spec=s,basis=basis,atoms=atoms,query_terms=qt,candidate_terms=ct)
                            t=perf_counter();r=issue_current_phase_expression(b,**kw);v=verify_current_phase_expression(cold,receipt=r,**kw);out['ms']+=(perf_counter()-t)*1000
                            assert v==r and b.dumps()==raw and r.source_calls==(2 if case=='direct'else 3 if case=='shared'else 4)
                            x=(points[f'q{i}']@_SIMPLEX).ravel();y=(points[f'c{i}']@_SIMPLEX).ravel();truth=float(np.mean(np.cos(TAU*(basis.matrix@(x-y)))))
                            assert r.independent_score[0]<=truth<=r.independent_score[1] and r.shared_score[0]<=truth<=r.shared_score[1]
                            out['n']+=1;out['source_calls']+=r.source_calls+v.source_calls;out['source_bytes']+=r.source_bytes+v.source_bytes;out['coordinate_bytes']+=r.coordinate_wire_bytes;out['logical_bits']+=r.unique_coordinate_bits
                            for name,score in (('independent',r.independent_score),('shared',r.shared_score)):
                                out[name+'_width']+=score[1]-score[0]
                                state=1 if score[0]>.5 else -1 if score[1]<.5 else 0
                                assert state==0 or state==1 and truth>.5 or state==-1 and truth<.5
                                out[name+'_strict']+=int(state!=0)
                        rows.append(out)
    return dict(rows=rows,caveat='Actual typed HKB current source and cold reissue, generated source coordinates. Shared alias exact source vs distinct source equal numerical context, direct no-context control. No graph/native or semantic authority.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
