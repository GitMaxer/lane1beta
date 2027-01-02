from .test_partial_transport_path import transport_world
from .transport_observation_audit import audit_transport_target

def test_observed_target_remains_separate_from_wrong_or_stale_transport():
    b,s,a,m,h,y=transport_world(mode='aligned',held_shift=.05);r=tuple(zip(h,s[2].packets[60:],strict=True));before=b.dumps()
    cfg=dict(overlap_errors=(.005,.005),intermediate_radii=(1.2,))
    out=audit_transport_target(b,a,m,r,**cfg)
    assert all(v.status=='observed_disagrees_with_declared_bound'and v.overlap_error>v.declared_bound and not v.execution_permitted for v in out.rows)
    assert out.target_calls==len(r)and b.dumps()==before
    observed=tuple(v.observed for v in out.rows)
    b.revoke(a.region('c').point(m[1].fit_anchors[0]).pins[0])
    after=audit_transport_target(b,a,m,r,**cfg)
    assert after.path_status=='unqualified_path_support' and all(v.status=='observed_without_current_transport'for v in after.rows)
    assert tuple(v.observed for v in after.rows)==observed
    swapped=((r[0][0],r[1][1]),(r[1][0],r[0][1]),*r[2:])
    wrong=audit_transport_target(b,a,m,swapped,**cfg)
    assert all(v.observed is None and v.status=='target_unobserved_or_wrong_anchor'for v in wrong.rows[:2])

def test_observed_unknown_complement_not_filled_by_path():
    b,s,a,m,h,y=transport_world(mode='mixed');r=tuple(zip(h,s[2].packets[60:],strict=True))
    out=audit_transport_target(b,a,m,r,overlap_errors=(.005,.005),intermediate_radii=(1.2,))
    assert all(v.status=='observed_within_declared_bound'and len(v.observed.coordinate)==2 and len(v.conditional.coordinates)==1 and v.conditional.unknown_rank==1 for v in out.rows)

def test_foreign_atlas_label_never_reads_target_under_wrong_namespace():
    from dataclasses import replace
    b,s,a,m,h,y=transport_world();r=tuple(zip(h,s[2].packets[60:],strict=True))
    out=audit_transport_target(b,replace(a,namespace='foreign-namespace'),m,r)
    assert out.path_status=='foreign_atlas_namespace'and out.hkb_calls==out.target_calls==0 and all(v.observed is None for v in out.rows)
