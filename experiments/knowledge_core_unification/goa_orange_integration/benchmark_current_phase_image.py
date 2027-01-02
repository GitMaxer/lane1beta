"""Actual typed HKB source cells mapped into explicit FPE phase bases."""
import json
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from ..goa_orange.cross_space import RegionSpec,_SIMPLEX
from ..goa_orange.test_cross_space import packet,witness
from .observed_facet_bounds import FacetRequest
from .current_phase_image import PhaseBasis,issue_current_phase_pair,verify_current_phase_pair
from .phase_arc_geometry import TAU

def run():
    rows=[]
    for seed in (25721,25723,25729):
        rng=np.random.default_rng(seed)
        for d in (9,24,64):
            names=tuple(f'c{i}'for i in range(12))
            b=KnowledgeBody(f'g85-{seed}-{d}',(*names,*(f'src:{k}'for k in names)),{'loc':('observer','object')});refs=[];points=[]
            for i,k in enumerate(names):
                p=rng.dirichlet([1,1,1],size=d);points.append(p);point=p@_SIMPLEX
                keep=np.arange(d)if i%2==0 else np.flatnonzero(rng.random(d)>.25)
                if not len(keep):keep=np.array([0])
                for g in range(2):b.write(witness('target',f'src:{k}',k,point[keep].ravel(),f'{k}:{g}',labels=tuple(LABELS[j]for j in keep),source=f'{k}:{g}'))
                pk=packet('target',f'src:{k}');f=b.read(pk);refs.append(FacetRequest(f.anchor,f.identity,pk))
            s=RegionSpec('target','scope','target',1,LABELS[:d],tuple(r.packet for r in refs));raw=b.dumps();cold=KnowledgeBody.loads(raw)
            for planes in (32,128):
                A=rng.normal(size=(planes,2*d))*.25/np.sqrt(d);a=PhaseBasis(A,np.zeros(planes))
                cases={'identity':a,'near':PhaseBasis(A+rng.normal(size=A.shape)*.03/np.sqrt(d),np.full(planes,.02)),
                       'unrelated':PhaseBasis(rng.normal(size=A.shape)*.25/np.sqrt(d),rng.uniform(-.1,.1,planes))}
                for case,bb in cases.items():
                    for depth in (3,6,12):
                        out=dict(seed=seed,facets=d,planes=planes,case=case,depth=depth,n=0,source_calls=0,source_bytes=0,logical_bits=0,coordinate_bytes=0,independent_width=0.,shared_width=0.,independent_strict=0,shared_strict=0,ms=0.)
                        for p,request in zip(points,refs):
                            x=(p@_SIMPLEX).ravel();truth=float(np.mean(np.cos(TAU*(a.matrix@x+a.bias-bb.matrix@x-bb.bias)*1.5)))
                            t=perf_counter();r=issue_current_phase_pair(b,namespace=b._owner.namespace,spec=s,request=request,basis_a=a,basis_b=bb,depths=np.full(d,depth),ratio=(3,2))
                            q=verify_current_phase_pair(cold,namespace=b._owner.namespace,spec=s,request=request,basis_a=a,basis_b=bb,receipt=r);out['ms']+=(perf_counter()-t)*1000
                            assert q==r and b.dumps()==raw and r.independent_score[0]<=truth<=r.independent_score[1] and r.shared_score[0]<=truth<=r.shared_score[1]
                            out['n']+=1;out['source_calls']+=r.source_calls+q.source_calls;out['source_bytes']+=r.source_bytes+q.source_bytes;out['logical_bits']+=r.logical_bits;out['coordinate_bytes']+=len(r.cell_packet)
                            for key,score in (('independent',r.independent_score),('shared',r.shared_score)):
                                out[key+'_width']+=score[1]-score[0]
                                decision=1 if score[0]>.5 else -1 if score[1]<.5 else 0
                                assert decision==0 or (decision==1 and truth>.5)or(decision==-1 and truth<.5)
                                out[key+'_strict']+=int(decision!=0)
                        rows.append(out)
    return dict(rows=rows,caveat='Actual typed HKB current source and cold reissue, generated underlying coordinates/oracle, caller explicit phase bases. Same source cell mapped under two orientations, fractional 3/2 on explicit lifted image. No semantic, native or graph authority.')
if __name__=='__main__':print(json.dumps(run(),indent=2))
