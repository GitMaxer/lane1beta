"""Controlled actual HKB sparse chart and existing facet packet read costs.

Numeric experiment, not native projection/knowledge admission. FIT/CAL
source/target support current and exact re-read before each held source
comparison. Held source has pre-existing full, per-facet, and multi-facet
packets; no arbitrary facet-filter API fabricated after training.
"""
from __future__ import annotations

from itertools import combinations
from dataclasses import replace
from time import perf_counter
import json
import numpy as np
from ..hkb.body import KnowledgeBody
from ..hkb.contract import LABELS
from .cross_space import RegionSpec,extract
from .cross_space_ranked import coalesce_groups
from .exact_scope import exact_atlas_equal
from .test_cross_space import packet,witness
from .observed_intermediate_hkb import FacetReadRequest,read_observed_rows
from .sparse_observed_map import fit_sparse_family,choose_sparse_control
from .benchmark_wisdm_interspace import weights

def fixture(seed):
    rng=np.random.default_rng(seed);ds,dt=12,6;nf,nc,nh=16,6,6;n=nf+nc+nh
    sl=tuple(LABELS[:6]);tl=tuple(LABELS[6:9]);blocks=tuple((i,i+1)for i in range(0,ds,2))
    truth=(1,4);columns=tuple(i for j in truth for i in blocks[j])
    X=rng.uniform(-.10,.10,(n,ds));U=np.linalg.qr(rng.normal(size=(4,2)))[0]
    Q=np.linalg.qr(rng.normal(size=(dt,2)))[0].T
    Y=1.2*(X[:,list(columns)]@U)@Q+rng.normal(0.,.002,(n,dt))
    entities=tuple(f"entity{i:04d}"for i in range(n));ident=list(entities)
    ident.extend(f"{ctx}:{i}:full"for ctx in ("source","target")for i in range(n))
    subsets=tuple(combinations(range(6),2))
    ident.extend(f"source:{i}:facet{j}"for i in range(nf+nc,n)for j in range(6))
    ident.extend(f"source:{i}:multi{a}{b}"for i in range(nf+nc,n)for a,b in subsets)
    b=KnowledgeBody(f"sparse-facets-{seed}",tuple(ident),{"loc":("observer","object")})
    data={};packets={};partial={};multi={}
    for ctx,labels,Z in (("source",sl,X),("target",tl,Y)):
        pp=[]
        for i,k in enumerate(entities):
            left=f"{ctx}:{i}:full";pp.append(packet(ctx,left))
            for j in range(2):
                group=f"actor:{i}:{j}";src=f"{left}:{j}"
                b.write(witness(ctx,left,k,Z[i],group,labels=labels,source=src))
                data[ctx,i,"full",j]=(group,src)
            if ctx=="source"and i>=nf+nc:
                for a in range(6):
                    left=f"source:{i}:facet{a}";ls=(sl[a],);coords=blocks[a]
                    partial[i,a]=FacetReadRequest(packet(ctx,left),ls)
                    for j in range(2):
                        # Same actor witnesses across views; not independent
                        # truth votes from each facet packet.
                        g=f"actor:{i}:{j}";src=f"{left}:{j}"
                        b.write(witness(ctx,left,k,X[i,list(coords)],g,labels=ls,source=src))
                        data[ctx,i,f"facet{a}",j]=(g,src)
                for a,c in subsets:
                    left=f"source:{i}:multi{a}{c}";ls=(sl[a],sl[c]);coords=(*blocks[a],*blocks[c])
                    multi[i,(a,c)]=FacetReadRequest(packet(ctx,left),ls)
                    for j in range(2):
                        g=f"actor:{i}:{j}";src=f"{left}:{j}"
                        b.write(witness(ctx,left,k,X[i,list(coords)],g,labels=ls,source=src))
                        data[ctx,i,f"multi{a}{c}",j]=(g,src)
        packets[ctx]=tuple(pp)
    ss=RegionSpec("source","scope","source",1,sl,packets["source"][:nf+nc])
    ts=RegionSpec("target","scope","target",1,tl,packets["target"][:nf+nc])
    support=extract(b,(ss,ts));anchors={p.identity:p.anchor for p in support.region("source").points}
    f=tuple(anchors[k]for k in entities[:nf]);c=tuple(anchors[k]for k in entities[nf:nf+nc])
    return b,ss,ts,support,f,c,entities,X,Y,blocks,truth,packets,partial,multi,data

def fit_current(support,f,c,blocks):
    a,b=(support.region(k)for k in ("source","target"))
    X,Y=(np.asarray([r.point(k).coordinate for k in f])for r in (a,b));g=np.asarray(coalesce_groups(a,b,f))
    assert not {p[2]for k in f for r in (a,b)for p in r.point(k).pins}&{p[2]for k in c for r in (a,b)for p in r.point(k).pins}
    fam=fit_sparse_family(X,Y,g,blocks,sizes=(2,),ranks=(2,))
    m=choose_sparse_control(fam,2,2,method="best")
    cx,cy=(np.asarray([r.point(k).coordinate for k in c])for r in (a,b));cg=coalesce_groups(a,b,c)
    z=m.overlap(m.selected_coordinates,cx[:,list(m.selected_coordinates)])
    yn=(cy-m.target_mean)/m.target_scale;measured,_=m.model.target_parts(yn)
    err=np.linalg.norm(z-measured,axis=1)
    w=weights(cg);baseline=float(w@np.sum(((yn@ m.model.Q.T))**2,axis=1))
    gain=1.-float(w@(err**2))/baseline if baseline>1e-14 else -1.
    coverage=float(w@np.sum(measured**2,axis=1))/max(1e-14,float(w@np.sum((yn-m.model.origin)**2,axis=1)))
    qualified=bool(len(set(cg))>=3 and np.max(err)<=.35 and coverage>=.20 and gain>=.05)
    return m,qualified,float(np.max(err)),coverage,gain

def panel(seed):
    b,ss,ts,support,f,c,entities,X,Y,blocks,truth,packets,partial,multi,data=fixture(seed)
    before=b.dumps();t0=perf_counter();m,qualified,err,cov,gain=fit_current(support,f,c,blocks);fit_ms=1000*(perf_counter()-t0)
    row=dict(seed=seed,true_blocks=truth,selected_blocks=m.selected_blocks,coordinates=m.selected_coordinates,
             map_bytes=m.map_bytes,fit_ms=fit_ms,qualified=qualified,cal_max=err,cal_coverage=cov,cal_gain=gain,
             held=[],events=[])
    if not qualified:return row
    # Revalidate exact complete FIT/CAL support and exact sparse selection.
    current=extract(b,(ss,ts));assert exact_atlas_equal(current,support)
    refitted,qualified2,*_=fit_current(current,f,c,blocks)
    assert qualified2 and refitted.digest==m.digest and b.dumps()==before
    row["source_support_calls"]=current.hkb_calls
    for i in range(22,28):
        k=entities[i];expected=b._anchors[k].digest
        req_pair=tuple(partial[i,j]for j in m.selected_blocks)
        req_multi=(multi[i,m.selected_blocks],)
        req_full=(FacetReadRequest(packets["source"][i],ss.labels),)
        chart=replace(ss,packets=tuple(r.packet for r in (*req_pair,*req_multi,*req_full)))
        kw=dict(namespace=b._owner.namespace,chart=chart,expected_anchor=expected,expected_identity=k,
                expected_roles=("loc","observer","object"))
        methods=(("per_facet",req_pair),("preexisting_multi_facet",req_multi),("full_direct",req_full))
        order=(i+seed)%3;observed={};timed={}
        for name,req in (*methods[order:],*methods[:order]):
            t0=perf_counter();observed[name]=read_observed_rows(b,requests=req,**kw);timed[name]=1000*(perf_counter()-t0)
        assert all(r.status=="observed_rows_only"for r in observed.values())
        output={}
        for name,r in observed.items():
            vals=dict(zip(r.bundle.coordinates,r.bundle.values,strict=True))
            # Explicit selected observed coordinate extraction; direct
            # full read actually contains all values, not hidden fill.
            z=m.project_observed(m.selected_coordinates,tuple(vals[j]for j in m.selected_coordinates))
            assert z.status=="sparse_numeric_candidate_only"
            output[name]=dict(overlap=z.overlap_coordinates,calls=r.hkb_calls,
                bytes=r.packet_bytes+r.frame_bytes,groups=len(r.bundle.groups),coordinates=len(r.bundle.coordinates),read_ms=timed[name])
        base=np.asarray(output["full_direct"]["overlap"])
        for name in ("per_facet","preexisting_multi_facet"):
            assert np.max(abs(np.asarray(output[name]["overlap"])-base))<1e-12
        missing=read_observed_rows(b,requests=(req_pair[0],),**kw).bundle
        assert m.project_observed(missing.coordinates,missing.values).status=="missing_sparse_coordinates"
        assert b.dumps()==before
        row["held"].append(dict(actor=i,views=output,missing_refused=True,unknown_rank=m.model.unknown_target_rank))
    # Target-held values read only after held source numeric predictions.
    target=extract(b,(replace(ts,packets=packets["target"][22:]),)).region("target")
    for h in row["held"]:
        y=np.asarray(target.point(b._anchors[entities[h["actor"]]].digest).coordinate)
        yn=(y-m.target_mean)/m.target_scale;true,_=m.model.target_parts(yn)
        h["held_overlap_error"]=float(np.linalg.norm(np.asarray(h["views"]["full_direct"]["overlap"])-true))
    # Current source-map support mutation explicitly detected before a
    # subsequent source read; no cached factual qualification.
    b.revoke(support.region("target").point(f[0]).pins[0])
    stale=extract(b,(ss,ts));assert not exact_atlas_equal(stale,support)
    row["events"].append("relevant_fit_source_revocation_blocks_map")
    return row

def run():return [panel(seed)for seed in (619,631,643,659,673,691)]

if __name__=="__main__":
    print(json.dumps(dict(version="goa.sparse-hkb-facets.v1",rows=run()),sort_keys=True,indent=2))
