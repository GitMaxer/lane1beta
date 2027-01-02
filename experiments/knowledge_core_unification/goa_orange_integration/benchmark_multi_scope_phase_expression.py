"""Actual HKB generated multi-scope controlled reference vs shared issuance."""
import json
from hashlib import sha256
from time import perf_counter
from statistics import median
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import Query
from ..goa_orange.cross_space import Receipt
from .role_refinement import _field
from .test_multi_scope_phase_expression import fixture,actual_point,oracle
from .current_phase_image import PhaseBasis,phase_image
from .phase_fractional_geometry import fractional_lifted_arc,_ratio
from .phase_lineage import PhaseBindingScope
from .phase_arc_geometry import resonance_bounds
from .triangular_facet_geometry import triangular_envelope
from .triangular_facet_wire import encode_triangle_wire
from .multi_scope_phase_expression import ScopedPhaseAtom,issue_multi_scope_phase_expression,verify_multi_scope_phase_expression


def reference(body,atoms,qt,ct,planes):
    """Strong no-cache reference: independently read every declared source;
    then share only identical explicit chart/representation/packet atoms.
    Actual source proof must match on repeat, not numeric equality alone.
    """
    s=PhaseBindingScope('reference',planes);known={};proofs={};expr={};source_bytes=coordinate_bytes=bits=0
    for a in atoms:
        p=Query.parse(a.request.packet).wire();f=body.read(p);fw=f.wire();source_bytes+=len(p)+len(fw)
        rc=Receipt(p,f);value,why,proof=_field(f,rc,a.request,a.spec.labels,a.spec.key,(rc.key,sha256(fw).hexdigest(),len(fw),rc.roles))
        assert why is None
        k=np.where(np.isfinite(value).all(-1),a.depths,0)
        chart=(a.spec.key,a.spec.scope,a.spec.context,a.spec.time,a.spec.labels)
        key=(p,chart,a.basis.digest,a.depths,_ratio(*a.ratio))
        if key in known:
            assert proofs[key]==proof
        else:
            cell=triangular_envelope(value,k,engine='vectorized');wire=encode_triangle_wire(cell)
            arc=fractional_lifted_arc(phase_image(cell,a.basis),*key[-1])
            known[key]=s.atom(s.observe(arc,rc.key));proofs[key]=proof
            coordinate_bytes+=len(wire);bits+=cell.logical_bits
        expr[a.name]=known[key]
    def make(terms):
        e=s.identity()
        for name,k in terms:
            for _ in range(abs(k)):e=s.bind(e,expr[name],inverse=k<0)
        return e
    q=make(qt);c=make(ct)
    i=resonance_bounds(s.evaluate(q),s.evaluate(c));r=s.resonance(q,c)
    return (i.lower,i.upper),(r.lower,r.upper),len(atoms),source_bytes,coordinate_bytes,bits


def run():
    from dataclasses import replace
    rows=[]
    for seed in (43111,43117,43123):
        b,refs,_,_,_=fixture(seed);raw=b.dumps();cold=KnowledgeBody.loads(raw)
        rng=np.random.default_rng(seed)
        for planes in (8,32,128,256):
            M=rng.normal(size=(planes,4))*.1
            base=PhaseBasis(M,np.zeros(planes));small=PhaseBasis(M[:,:2],np.full(planes,.01))
            for depth in (2,4,8):
                def atom(name,i,basis=base,ratio=(1,1)):
                    spec,req=refs[i];return ScopedPhaseAtom(name,spec,req,basis,'bench-phase',(depth,depth),ratio)
                query=atom('q',0);candidate=atom('c',1);ctx=atom('ctx',2,ratio=(1,2))
                alias=replace(ctx,name='alias',request=replace(ctx.request,packet=b' '+ctx.request.packet+b'\n'))
                # Same canonical packet in a *different* chart; do not share
                # expression uncertainty, but one actual source read still serves both.
                chart=replace(query,name='chart',spec=replace(query.spec,key='small-view',labels=query.spec.labels[:1]),basis=small,depths=(depth,))
                atoms=(query,candidate,ctx,alias,chart)
                qt=(('q',1),('ctx',1),('chart',1));ct=(('c',1),('alias',1),('chart',1))
                kw=dict(namespace=b._owner.namespace,convention='bench-phase',planes=planes,atoms=atoms,query_terms=qt,candidate_terms=ct)
                points={a.name:actual_point(b,a)for a in atoms};truth=oracle(atoms,qt,ct,points)
                ref_ms=[];new_ms=[];cold_ms=[]
                for j in range(3):
                    def direct():
                        t=perf_counter();r=reference(b,atoms,qt,ct,planes);ref_ms.append((perf_counter()-t)*1000);return r
                    def prepared():
                        t=perf_counter();r=issue_multi_scope_phase_expression(b,**kw);new_ms.append((perf_counter()-t)*1000);return r
                    if j%2==0:r=direct();x=prepared()
                    else:x=prepared();r=direct()
                    t=perf_counter();v=verify_multi_scope_phase_expression(cold,receipt=x,**kw);cold_ms.append((perf_counter()-t)*1000)
                    assert v==x and b.dumps()==raw and cold.dumps()==raw
                    assert (x.independent_score,x.shared_score,x.coordinate_wire_bytes,x.unique_coordinate_bits)==(r[0],r[1],r[4],r[5])
                    assert x.shared_score[0]<=truth<=x.shared_score[1] and x.independent_score[0]<=truth<=x.independent_score[1]
                rows.append(dict(seed=seed,planes=planes,depth=depth,repeats=3,reference_source_calls=r[2],
                    prepared_source_calls=x.source_calls,reference_source_bytes=r[3],prepared_source_bytes=x.source_bytes,
                    unique_atom_count=len(x.atoms),coordinate_bytes=x.coordinate_wire_bytes,coordinate_bits=x.unique_coordinate_bits,
                    reference_ms=median(ref_ms),prepared_ms=median(new_ms),cold_verify_ms=median(cold_ms),
                    independent_width=x.independent_score[1]-x.independent_score[0],shared_width=x.shared_score[1]-x.shared_score[0]))
    return dict(rows=rows,exact_reference_comparisons=sum(r['repeats']for r in rows),
                caveat='3 authored HKB worlds; fresh actual source reads all arms; reference re-reads declared atoms then exact alias correlation; current model proof/recipe overhead included only prepared, no fair latency advantage claimed; coordinate bytes not RSS; no semantic alignment/source authority/native ticks.')


if __name__=='__main__':print(json.dumps(run(),indent=2))
