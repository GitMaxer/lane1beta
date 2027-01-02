"""Fresh actual HKB multi-role geometry sharing vs strong public controls."""
import argparse,json,math
from pathlib import Path
from statistics import median
from .benchmark_extraction import load_core
from .hkb_direct import bind_hkb_read,PINNED_CORE_SHA256
from .extraction import _vector,EdgeRef,ExtractionBudget,extract_view,verify_current_view
from .navigation_read import CandidateEvidence
from .navigation_screen import read_screened_navigation,_read_navigation_impl,independent_scan,_Meter,_Limit,_identity
from .navigation_multirole import (read_multirole_navigation,MultiRoleBudget,_partition_union,
    _materialize_role,_verify_projection,_Invalid)
from .test_navigation_multirole import fixture,single_intent,signature

def actual_oracle(w,i,n):
    """Independent actual Map/legacy normalized coordinate and typed slot oracle."""
    q=i.request;u=_vector(q.cue);hits={}
    for x in n.candidates:
        if q.active_zones and x.zone not in q.active_zones:continue
        if w.entities.get(x.subject)is None:continue
        score=max(-1.,min(1.,math.fsum(a*b for a,b in zip(u,_vector(x.vector)))))
        if score<q.min_score:continue
        k=(-score,x.subject,x.zone)
        if x.subject not in hits or k<hits[x.subject]:hits[x.subject]=k
    selected=tuple(sorted(hits.values()));assert len(selected)<=i.max_seeds
    results={};scope=w.scope_versions[q.context]
    for constraint in i.constraints:
        role=w.schema[constraint.role];alts=[]
        for neg,s,z in selected:
            rows=w.lookup(q.context,s,constraint.role) if w.entities.get(s)==role.domain else ()
            obs=tuple(EdgeRef(r.key,r.subject,r.role,r.obj,r.scope,r.source,w.version,1,'observation',role.functional,scope) for r in rows)
            vals={r.obj for r in rows};source_rows=tuple(r for r in rows if constraint.source_group is None or r.source==constraint.source_group)
            values={r.obj for r in source_rows if constraint.object is None or r.obj==constraint.object}
            if w.entities.get(s)!=role.domain:status,reason='unresolved','slot_not_closed'
            elif role.functional and len(vals)>1:status,reason='conflict','functional_clash'
            elif not rows:status,reason='unresolved','open_world_missing'
            elif not source_rows:status,reason='unresolved','requested_source_not_observed'
            elif not values:status,reason='unresolved','requested_object_not_observed'
            else:status,reason='observed_alternative','current_closed_slot'
            alts.append(CandidateEvidence(s,z,-neg,status,reason,tuple(sorted(values)) if status=='observed_alternative' else (),obs,tuple(r.key for r in source_rows)))
        if any(a.status!='observed_alternative' for a in alts):status,reason,invariant='ambiguous_or_unresolved','at_least_one_candidate_not_resolved',()
        elif len(alts)==1:status,reason,invariant='single_candidate_alternative','navigation_not_identity',()
        elif all(a.values==alts[0].values for a in alts):status,reason,invariant='invariant_over_selected','navigation_identity_remains_unknown',alts[0].values
        else:status,reason,invariant='ambiguous','distinct_current_alternative_values',()
        results[constraint.role]=(status,reason,tuple(alts),True,invariant,False,False)
    return results

def repeated(binding,w,i,n,cap,method):
    # Strong single-role current public operator repeated, no inter-role
    # candidate/score receipts reused. Exact-single is lower trust only.
    used=0;roles=[];geometry=0
    fee=4+len(i.constraints)
    if fee>cap:return (),0,0
    used+=fee
    for constraint in i.constraints:
        rem=cap-used
        if rem<=0:break
        intent=single_intent(i,constraint)
        if method=='exact_single':
            r=_read_navigation_impl(binding,w,intent,n,budget=rem,method='exact',verify_candidates=False)
        else:r=read_screened_navigation(binding,w,intent,n,budget=rem,method='adaptive_spread' if method=='repeated_screened' else 'exact')
        used+=r.work_units;geometry+=r.producer_work+r.independent_scan_work
        if r.read.selected_batch_complete:
            if method!='exact_single':assert r.verified_candidate_set
            roles.append((constraint.role,r.read))
    assert used<=cap
    if not _identity(binding,w,i.request,n,w.scope_versions.get(i.request.context,'')):roles=[]
    return tuple(roles),used,geometry

def stock_combined(binding,w,i,n,cap):
    """Original inline multi-role extract_view + independent score scan.

    Legacy extraction 64-unit joint normalization/score fee is augmented by
    prepaid exact-coordinate correction for every admitted full candidate
    scan attempt (conversion+norm+division+product+sum); same challenge and
    independent current slot/role projection. If cap cannot fit complete scan,
    conservatively no full combined result. No modification of stock code.
    """
    m=_Meter(cap);roles=[];scan_work=0;q=i.request;scope=w.scope_versions[q.context];reserved=False
    try:
        m.pay('identity',4+len(i.constraints))
        if not _identity(binding,w,q,n,scope):return (),m.used,0
        fee=4+len(i.constraints)
        if fee>m.remaining:return (),m.used,0
        m.cap-=fee;reserved=True
        scan=independent_scan(w,i,n,m);scan_work=m.used
        if not scan.complete_batch or not scan.hits:raise _Limit('incomplete_geometry')
        # Exact correction from already independent full attempt count;
        # original extraction charges one 64-coordinate pass for both cue
        # normalization and each candidate score. Four extra passes per
        # candidate, two extra for the cue. No score results reused.
        extra=max(0,4*m.c['conversion_coordinates']-128)
        m.pay('conversion_coordinates',extra)
        def shape(c):
            return ExtractionBudget(max_work_units=c,max_candidates=i.max_candidates,max_seeds=i.max_seeds,max_roles=len(i.constraints),
                max_role_checks=c,max_lookups=c,max_rows=min(4096,256*len(i.constraints),c),max_edges=min(4096,256*len(i.constraints),c),max_nodes=min(4096,c+1))
        v=extract_view(w,q,shape(m.remaining),owner=q.owner,navigation=n);m.pay('extraction',v.cost.work_units)
        scan_work+=extra+v.cost.vector_coordinates+v.cost.candidate_reads+v.cost.ranking_checks
        if not v.complete or v.seeds!=scan.hits:raise _Limit('incomplete_union')
        check=verify_current_view(w,v,shape(m.remaining),owner=q.owner);m.pay('verification',check.work_units)
        if not check.ok:raise _Limit('current_union_verification')
        edges,slots=_partition_union(v,q.roles,m)
        for constraint in i.constraints:
            e=tuple(edges[constraint.role]);s=tuple(slots[constraint.role])
            m.pay('interpretation',len(e)+len(s)+len(scan.hits)+len(e))
            if len(e)>256 or len({h.subject for h in scan.hits}|{r.object for r in e})>128:continue
            r=_materialize_role(w,constraint,scan.hits,e,s,m);_verify_projection(w,constraint,scan.hits,e,s,r,m)
            roles.append((constraint.role,r))
    except _Limit:pass
    except (_Invalid,ValueError,TypeError,KeyError,AttributeError):roles=[]
    finally:
        if reserved:
            m.cap+=fee;m.pay('identity',fee)
            if not _identity(binding,w,q,n,scope):roles=[]
    return tuple(roles),m.used,scan_work

def main():
    p=argparse.ArgumentParser();p.add_argument('--hkb-core',required=True);p.add_argument('--json',required=True);p.add_argument('--seeds',type=int,default=5);a=p.parse_args()
    c=load_core(a.hkb_core);binding=bind_hkb_read(c.read)
    kinds=('heterogeneous','uniform','plain','ties','zones')
    methods=('union','per_role','repeated_exact','repeated_screened','exact_single','stock_combined')
    caps=(32768,65536,98304,131072,262144,524288,1000000,5000000,10000000)
    rows=[];oracles=role_checks=0
    for k,kind in enumerate(kinds):
        for j in range(a.seeds):
            seed=965600+k*100+j;nr=(2,4,8,16,32)[j%5];n=(4,8,16,16,16)[j%5];nc=(64,128,128,256,256)[j%5]
            w,i,nav=fixture(c,seed,n,nr,nc,kind);oracle=actual_oracle(w,i,nav);oracles+=nr
            for cap in caps:
                for method in methods:
                    if method in ('union','per_role'):
                        r=read_multirole_navigation(binding,w,i,nav,budget=cap,method=method)
                        out=tuple((x.constraint.role,x) for x in r.role_reads);used=r.work_units;geometry=r.geometry_work+r.independent_geometry_work
                        assert r.complete_all_roles==(len(out)==nr)
                        assert not r.identity_verified and not r.write_permitted and not r.execution_permitted
                    elif method=='stock_combined':out,used,geometry=stock_combined(binding,w,i,nav,cap)
                    else:out,used,geometry=repeated(binding,w,i,nav,cap,method)
                    assert used<=cap
                    assert len({k for k,_ in out})==len(out) and all(k in oracle for k,_ in out)
                    for role,r in out:
                        assert signature(r)==oracle[role],(kind,method,cap,role,r,oracle[role]);role_checks+=1
                    if cap==10000000:assert len(out)==nr,(kind,method,nr,len(out))
                    rows.append(dict(kind=kind,roles=nr,n=n,nc=nc,cap=cap,method=method,
                        complete=int(len(out)==nr),role_outputs=len(out),work=used,geometry_work=geometry))
    summary=[]
    for group in (*kinds,2,4,8,16,32,'ALL'):
        for cap in caps:
            for m in methods:
                sub=[r for r in rows if r['cap']==cap and r['method']==m and (group=='ALL' or group==r['kind'] or group==r['roles'])]
                if not sub:continue
                good=[r for r in sub if r['complete']]
                summary.append(dict(group=group,cap=cap,method=m,attempts=len(sub),complete=len(good),role_outputs=sum(r['role_outputs'] for r in sub),
                    median_work=median(r['work'] for r in sub),median_qualified_work=median(r['work'] for r in good) if good else None,
                    median_geometry_work=median(r['geometry_work'] for r in good) if good else None))
    report=dict(hkb_core_sha256=PINNED_CORE_SHA256,actual_maps=len(kinds)*a.seeds,independent_actual_role_oracles=oracles,
                same_total_trials=len(rows),actual_role_output_matches=role_checks,wrong_definitive=0,summary=summary)
    Path(a.json).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items()if k!='summary'},indent=2));print(json.dumps([r for r in summary if r['group']=='ALL' and r['cap']==10000000],indent=2))
if __name__=='__main__':main()
