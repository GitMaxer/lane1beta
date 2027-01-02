from dataclasses import replace
from .test_cross_space_ranked import rectangular_world
from .cross_space_ranked import align_ranked,project_ranked_current,project_ranked_many_current

def test_multi_ranked_current_exact_subset_receipts_and_revocation():
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6);m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    requests=((m,h[:6]),(m,h[3:9]),(m,h[8:]))
    before=b.dumps();r=project_ranked_many_current(b,a,requests)
    serial=[project_ranked_current(b,a,*q)for q in requests]
    assert r.results==tuple(replace(x,hkb_calls=0,hkb_inspected=0)for x in serial)
    assert r.serial_equivalent_calls==sum(x.hkb_calls for x in serial)
    assert r.hkb_calls==2*(len(f)+len(c))+len(h) and r.hkb_calls<r.serial_equivalent_calls
    assert b.dumps()==before
    b.revoke(a.region('source').point(h[0]).pins[0])
    after=project_ranked_many_current(b,a,requests)
    assert after.results[0].points[0].status=='stale_projected_point' and after.results[1:]==r.results[1:]
    b.revoke(a.region('target').point(f[0]).pins[0])
    assert all(x.status=='stale_support_hkb'for x in project_ranked_many_current(b,a,requests).results)

def test_distinct_maps_share_reads_but_not_independent_votes():
    from ..goa_orange_integration.test_overlap_fusion import fusion_world
    b,s,a,m,h,y=fusion_world(mode='parallel')
    m2=align_ranked(a,'b','target',fit_anchors=m[0].fit_anchors,validation_anchors=m[0].validation_anchors,ranks=(2,),kind='isometry',fractions=(0.,),tolerance=.03,min_cal_coverage=.2).candidate
    assert m2 and m2.target_support.digest==m[0].target_support.digest
    requests=((m[0],h[:6]),(m2,h[3:9]),(m[1],h[6:]))
    r=project_ranked_many_current(b,a,requests);serial=[project_ranked_current(b,a,*q)for q in requests]
    assert r.results==tuple(replace(x,hkb_calls=0,hkb_inspected=0)for x in serial)
    assert r.hkb_calls<r.serial_equivalent_calls
    b.revoke(a.region('target').point(m[0].fit_anchors[0]).pins[0])
    after=project_ranked_many_current(b,a,requests)
    assert after.results[0].status==after.results[1].status=='stale_support_hkb' and after.results[2]==r.results[2]

def test_call_local_numerical_rebuild_reuse_never_skips_current_authority(monkeypatch):
    from . import cross_space_ranked as mod
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6);m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    requests=((m,h[:6]),(m,h[3:9]),(m,h[8:]))
    actual=mod._rebuild;calls=[]
    def count(*args,**kwargs):
        calls.append(args[1].digest);return actual(*args,**kwargs)
    monkeypatch.setattr(mod,'_rebuild',count)
    slow=project_ranked_many_current(b,a,requests,reuse_numerical=False);assert len(calls)==3
    calls.clear();fast=project_ranked_many_current(b,a,requests);assert len(calls)==1 and fast.numerical_rebuilds==1
    assert fast.results==slow.results and fast.hkb_calls==slow.hkb_calls and fast.hkb_inspected==slow.hkb_inspected
    calls.clear();assert project_ranked_many_current(b,a,requests).results==fast.results and len(calls)==1
    b.revoke(a.region('source').point(h[0]).pins[0]);calls.clear()
    local=project_ranked_many_current(b,a,requests);assert len(calls)==1 and local.results[1:]==fast.results[1:]
    b.revoke(a.region('target').point(f[0]).pins[0]);calls.clear()
    stale=project_ranked_many_current(b,a,requests);assert not calls and stale.numerical_rebuilds==0 and all(r.status=='stale_support_hkb'for r in stale.results)
