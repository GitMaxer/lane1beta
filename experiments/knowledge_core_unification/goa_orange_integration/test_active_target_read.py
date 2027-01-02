from dataclasses import replace
import pytest
from ..goa_orange.test_cross_space_ranked import rectangular_world
from ..goa_orange.cross_space_ranked import align_ranked
from .active_target_read import acquire

def setup():
    b,s,a,f,c,h,*_=rectangular_world(nfit=24,ncal=6)
    m=align_ranked(a,'source','target',fit_anchors=f,validation_anchors=c,tolerance=.05).candidate
    requests=tuple(zip(h,s[1].packets[len(f)+len(c):],strict=True))
    return b,a,m,c,requests

def test_full_matches_fixed_subset_only_and_hkb_unchanged():
    b,a,m,c,r=setup();before=b.dumps()
    full=acquire(b,a,m,c[0],r,budget=len(r),policy='fixed')
    overlap=acquire(b,a,m,c[0],r,budget=len(r))
    assert full.ranked==overlap.ranked and overlap.status=='complete_observed_ranking'
    assert full.hkb_calls==len(r)+1 and overlap.hkb_calls>full.hkb_calls
    subset=acquire(b,a,m,c[0],r,budget=3)
    assert subset.status=='observed_subset_only' and len(subset.unread)==9 and subset.target_calls==3
    assert all(t in full.ranked for t in subset.ranked) and not subset.execution_permitted
    assert b.dumps()==before

def test_unobserved_wrong_packet_stale_support_and_roles():
    b,a,m,c,r=setup()
    # Swap valid typed packets rather than fabricating a false identity.
    swapped=((r[0][0],r[1][1]),(r[1][0],r[0][1]),*r[2:])
    q=acquire(b,a,m,c[0],swapped,budget=len(r),policy='fixed')
    assert len(q.refused)==2 and q.status=='observed_subset_only'
    with pytest.raises(ValueError):acquire(b,a,m,c[0],((r[0][0],m.source_support.spec.packets[0]),*r[1:]),budget=2)
    b.revoke(m.source_support.points[0].pins[0])
    q=acquire(b,a,m,c[0],r,budget=3)
    assert q.status=='uncurrent_projection' and q.target_calls==0

def test_batch_direct_matches_serial_with_charged_shared_reads_and_refusals():
    from .active_target_read import acquire_direct_batch
    b,a,m,c,r=setup()
    before=b.dumps()
    for requests in (r,((r[0][0],r[1][1]),(r[1][0],r[0][1]),*r[2:])):
        result=acquire_direct_batch(b,a,m,c[:3],requests)
        assert result.hkb_calls==15 and result.target_calls==12
        for anchor,row in zip(c[:3],result.results,strict=True):
            serial=acquire(b,a,m,anchor,requests,budget=len(r),policy='fixed')
            assert (row.status,row.ranked,row.refused,row.order)==(serial.status,serial.ranked,serial.refused,serial.order)
    assert b.dumps()==before
    b.revoke(a.region('target').point(c[0]).pins[0])
    result=acquire_direct_batch(b,a,m,c[:3],r)
    assert result.results[0].status=='stale_query' and result.results[1].status=='complete_observed_ranking'
