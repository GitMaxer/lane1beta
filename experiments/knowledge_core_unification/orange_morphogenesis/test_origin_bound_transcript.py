import unittest
from . import test_demonstration_transcript as fixtures
from .origin_bound_transcript import register_origins,admit_origin,resolve_origin
class OriginTests(unittest.TestCase):
    def test_equal_person_count_distinct_origins(self):
        x=fixtures.TranscriptTests();x.setUp();kw=dict(x.kw,min_participants=2);a=x.a
        demo=[r for r in a.frames.rows if r.role=='demonstration']
        ind=register_origins(a,[(r.group,r.participant) for r in demo],expected_frames=x.kw['expected_frames'],attestation_pin='a'*64)
        common=register_origins(a,[(r.group,'common') for r in demo],expected_frames=x.kw['expected_frames'],attestation_pin='b'*64)
        unknown=register_origins(a,[(r.group,None) for r in demo],expected_frames=x.kw['expected_frames'],attestation_pin='c'*64)
        req=(1,2);cg=('current','repeat');obs=('b1','b2')
        p=admit_origin(a,ind,req,cg,obs,expected_origin=ind.digest(),min_roots=2,**kw);self.assertIsNotNone(p)
        self.assertIsNone(admit_origin(a,common,req,cg,obs,expected_origin=common.digest(),min_roots=2,**kw))
        self.assertIsNone(admit_origin(a,unknown,req,cg,obs,expected_origin=unknown.digest(),min_roots=2,**kw))
        self.assertIsNone(resolve_origin(a,common,p,req,cg,obs,expected_receipt=p.digest(),expected_origin=common.digest(),min_roots=2,**kw))
        self.assertIsNotNone(resolve_origin(a,ind,p,req,cg,obs,expected_receipt=p.digest(),expected_origin=ind.digest(),min_roots=2,**kw))
