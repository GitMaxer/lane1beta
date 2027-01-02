"""N17 detached adversarial regression witnesses; no graph/native activity.

Uses existing actual HKB controlled fixtures and normal frozen dataclass
constructors, no core state mutation beyond legitimate source revoke controls.
Record historical false admissions vs safe controls, then rerun after fix.
"""
from dataclasses import replace
from hashlib import sha256
import json
from experiments.knowledge_core_unification.goa_orange.test_cross_space import world
from experiments.knowledge_core_unification.goa_orange.test_cross_space_ranked import rectangular_world
from experiments.knowledge_core_unification.goa_orange.cross_space import align,project_batch_current,requalify,extract
from experiments.knowledge_core_unification.goa_orange.cross_space_ranked import align_ranked,project_ranked_current,project_ranked_many_current,prepare_ranked,project_ranked_prepared_current
from experiments.knowledge_core_unification.goa_orange.reduced_rank_interspace import RankMap
from experiments.knowledge_core_unification.goa_orange_integration.atlas_query import rank_atlas_batch
from experiments.knowledge_core_unification.goa_orange_integration.context_product_atlas import ProductFactor,rank_context_product
from experiments.knowledge_core_unification.goa_orange_integration.test_overlap_fusion import fusion_world
from experiments.knowledge_core_unification.goa_orange_integration.overlap_product_atlas import OverlapFactor,rank_overlap_product
from experiments.knowledge_core_unification.goa_orange_integration.test_partial_transport_path import transport_world
from experiments.knowledge_core_unification.goa_orange_integration.partial_transport_path import transport_partial
from experiments.knowledge_core_unification.goa_orange_integration.transport_observation_audit import audit_transport_target
from experiments.knowledge_core_unification.goa_orange_integration.compact_atlas import compact,restore,_encode
from experiments.knowledge_core_unification.hkb.body import KnowledgeBody

FORGED=('forged-source',999,'forged-group','a'*64,'b'*64)


def modify_point_evidence(atlas,regions,anchors,transform):
    out=[]
    for r in atlas.regions:
        pts=[]
        for p in r.points:
            if r.spec.key in regions and p.anchor in anchors:
                p=replace(p,evidence=tuple(replace(e,frame=replace(e.frame,pins=transform(e.frame.pins)))for e in p.evidence))
            pts.append(p)
        out.append(replace(r,points=tuple(pts)))
    return replace(atlas,regions=tuple(out))


def forged_pin():
    b,s,a,f,c,h,*_=world();before=b.dumps();m=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=1e-8).candidate
    bad=modify_point_evidence(a,('left',),(h[0],),lambda x:tuple(sorted(x+(FORGED,))))
    p=project_batch_current(b,bad,m,(h[0],));q=rank_atlas_batch(b,bad,m,(h[0],),(h[1],))
    factor=ProductFactor('left-right',bad,m,1.);g29=rank_context_product(b,(factor,),(h[0],),(h[1],),((1.,),))
    out=dict(atlas_digest_same=bad.digest==a.digest,requalify_current=requalify(b,bad,regions=('left','right')).current,projection_status=p.status,projected_forgery=any(FORGED in x.pins for x in p.points),rank_status=q.results[0].status,rank_forgery=any(FORGED in x.pins for x in q.results[0].candidates),g29_status=g29.results[0].status,g29_forgery=any(FORGED in v.pins for x in g29.results[0].candidates for v in x.factors),hkb_unchanged=b.dumps()==before)
    # Query-side forged evidence also internal to original Atlas, not actual
    # HKB. Existing map source/target digests are unchanged on defective code.
    badq=modify_point_evidence(a,('right',),(h[1],),lambda x:tuple(sorted(x+(FORGED,))))
    qr=rank_atlas_batch(b,badq,m,(h[0],),(h[1],));out['query_side_forgery']=any(FORGED in x.pins for x in qr.results[0].candidates)
    return out


def forged_cal_independence():
    b,s,a,f,c,h,*_=world(repeated_groups=True);before=b.dumps();legit=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=1e-8)
    bad=modify_point_evidence(a,('left','right'),c,lambda pins:tuple((p[0],p[1],'pretend-independence-'+p[2],p[3],p[4])for p in pins))
    m=align(bad,'left','right',fit_anchors=f,validation_anchors=c,tolerance=1e-8)
    p=project_batch_current(b,bad,m.candidate,(h[0],))if m.candidate is not None else None
    return dict(true_status=legit.status,forged_atlas_digest_same=bad.digest==a.digest,requalify_current=requalify(b,bad,regions=('left','right')).current,forged_fit_status=m.status,forged_projection_status=p.status if p else None,hkb_unchanged=b.dumps()==before)


def namespace_and_foreign():
    b,s,a,f,c,h,*_=rectangular_world();m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate;bad=replace(a,namespace='foreign-namespace')
    p=prepare_ranked(b,bad,m);r=project_ranked_current(b,bad,m,(h[0],));multi=project_ranked_many_current(b,bad,((m,(h[0],)),))
    out=dict(rigid_reference_current=requalify(b,bad,regions=('source','target')).current,prepare_status=p.status,single_status=r.status,batch_status=multi.results[0].status,claims_spoofed_atlas_digest=any(x.atlas_digest==bad.digest for x in r.points))
    b,s,a,f,c,h,x,*rest=world(nfit=8,ncal=4,nhold=2);data=rest[-1];n=len(x);ids=(*tuple(f'entity{i:04d}'for i in range(n)),'new-target','extra-origin','duplicate-origin',*(f'{ctx}:{i}'for ctx in ('left','right','other')for i in range(n)))
    foreign=KnowledgeBody('actual-foreign-namespace',ids,{'loc':('observer','object')})
    for raw in data.values():foreign.write(raw)
    fa=extract(foreign,s);m=align_ranked(a,'left','right',fit_anchors=f,validation_anchors=c,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.05,min_cal_coverage=.2).candidate
    out['actual_foreign_body']=dict(regions_equal=[r.digest==fa.region(r.spec.key).digest for r in a.regions],pins_equal=a.region('left').points[0].pins==fa.region('left').points[0].pins,anchors_equal=a.region('left').points[0].anchor==fa.region('left').points[0].anchor,prepare_status=prepare_ranked(foreign,a,m).status,single_status=project_ranked_current(foreign,a,m,(h[0],)).status)
    return out


def namespace_higher():
    b,s,a,m,h,*_=fusion_world();bad=replace(a,namespace='foreign-namespace');fs=(OverlapFactor('a',bad,m[0],1.),OverlapFactor('b',bad,m[1],1.));q=(m[0].fit_anchors[0],)
    g33=[]
    for share in(False,True):
        try:r=rank_overlap_product(b,fs,(h[0],),q,((.5,.5),),share_current_reads=share);g33.append((r.results[0].status,len(r.results[0].candidates)))
        except ValueError:g33.append(('refused',0))
    b,s,a,m,h,*_=transport_world();bad=replace(a,namespace='foreign-namespace');g39=[]
    for share in(False,True):
        try:g39.append(transport_partial(b,bad,m,(h[0],),share_current_reads=share).status)
        except ValueError:g39.append('refused')
    try:r=audit_transport_target(b,bad,m,((h[0],s[2].packets[60]),));g41=(r.path_status,r.rows[0].status)
    except ValueError:g41=('refused','refused')
    return dict(g33_serial_shared=g33,g39_serial_shared=g39,g41=g41)


def cache_controls():
    b,s,a,f,c,h,*_=rectangular_world();m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    # Numerically forged map (finite valid ridge dimensions), cannot qualify.
    bad=replace(m,map=RankMap(m.map.P*1.001,m.map.Q,m.map.origin,m.map.kind,m.map.requested_rank,m.map.fraction))
    request=((m,(h[0],)),(bad,(h[1],)),(m,(h[2],)))
    def run():
        x=project_ranked_many_current(b,a,request,reuse_numerical=True);y=project_ranked_many_current(b,a,request,reuse_numerical=False)
        return dict(statuses=[r.status for r in x.results],exact_all_results=x.results==y.results,shared_rebuilds=x.numerical_rebuilds,unshared_rebuilds=y.numerical_rebuilds,hkb_calls=x.hkb_calls,points=[p for p in x.results])
    base=run();b.revoke(a.region('source').point(h[0]).pins[0]);held=run();b.revoke(a.region('target').point(f[0]).pins[0]);stale=run()
    same_unchanged=held['points'][2]==base['points'][2]
    for d in(base,held,stale):del d['points']
    return dict(base=base,held=held,stale=stale,unaffected_result_exact=same_unchanged)


def ranked_evidence_control():
    b,s,a,f,c,h,*_=rectangular_world();m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    bad=modify_point_evidence(a,('source',),(h[0],),lambda x:tuple(sorted(x+(FORGED,))))
    p=project_ranked_current(b,bad,m,(h[0],h[1]));r=project_ranked_many_current(b,bad,((m,(h[0],)),(m,(h[1],))))
    return dict(single=[x.status for x in p.points],shared=[x.status for v in r.results for x in v.points],forged_pin_returned=any(FORGED in x.pins for x in p.points))


def g41_and_compact_controls():
    b,s,a,m,h,*_=transport_world(mode='mixed');requests=((h[0],s[2].packets[60]),(h[1],s[2].packets[61]));ref=audit_transport_target(b,a,m,requests)
    b.revoke(a.region('c').point(m[1].fit_anchors[0]).pins[0]);after=audit_transport_target(b,a,m,requests)
    wrong=audit_transport_target(b,a,m,((h[0],requests[1][1]),(h[1],requests[0][1])))
    b,s,a,f,c,h,*_=world();m=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=1e-8).candidate;r=rank_atlas_batch(b,a,m,(h[0],),(h[1],));raw=compact(r)
    env=json.loads(raw);env['payload']['pin_atoms'][0]=list(FORGED);env['sha256']=sha256(_encode(env['payload'])).hexdigest()
    # Canonical intern-order may reject mutated wire; construct equivalent
    # diagnostic value via public dataclass if so. No live authority claim.
    try:out=restore(_encode(env));rewritten_accepted=True
    except ValueError:
        c=r.results[0].candidates[0];c=replace(c,pins=tuple(sorted(c.pins+(FORGED,))));r=replace(r,results=(replace(r.results[0],candidates=(c,)),));out=restore(compact(r));rewritten_accepted=False
    return dict(g41_path_stale=after.path_status,independent_direct_observations_exact=tuple(v.observed for v in ref.rows)==tuple(v.observed for v in after.rows),wrong_swapped_targets_refused=all(v.observed is None for v in wrong.rows),compact_rehashed_wire_accepted=rewritten_accepted,compact_forged_diagnostic_pin=FORGED in out.results[0].candidates[0].pins,compact_execution_permitted=out.execution_permitted,compact_has_native_lease=hasattr(out,'lease'))


def run():
    return dict(forged_pin=forged_pin(),forged_cal=forged_cal_independence(),namespace=namespace_and_foreign(),namespace_higher=namespace_higher(),cache=cache_controls(),ranked_point=ranked_evidence_control(),g41_compact=g41_and_compact_controls())


if __name__=='__main__':print(json.dumps(run(),allow_nan=False))
