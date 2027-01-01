"""Small independent source-only native component adversaries; no teacher answers."""
import dataclasses,unittest
import torch
from pilot_scope import LiteralOccurrence,Registry
from writer import Bank
from gate import Observation,FixtureGrant,Gate
from ziwago.cognition.language.parts.readout_math import ReadoutMath

def init():
    b=Bank();b.sdr_column_usage.fill_(1.0);b.apical_min_resonance=.985;return b
def obs(event,literal,role='ORDER',q=None,wave=1):
    raw=literal.encode();r=LiteralOccurrence('fixture',event,0,event,raw,0,len(raw),role,'hypothesis',literal)
    if q is None:q=torch.eye(64)[0]
    ids=(11,22) if literal=='AB' else (22,11)
    s=ReadoutMath.compute_cortical_sdr2048(list(ids))
    return Observation(wave,0,event,r,ids,(0,1),ids,ids,q.numpy().tobytes(),q.numpy().tobytes(),s.numpy().tobytes())
class GateTests(unittest.TestCase):
    def setUp(self):
        self.a=obs('a','AB');self.b=obs('b','BA');self.e=obs('e','AB',wave=2);self.far=obs('far','AB',q=torch.eye(64)[1],wave=3)
        self.r=Registry()
        for o in (self.a,self.b,self.e,self.far):self.r.add(o.receipt)
        self.grants=(FixtureGrant(self.a,'NEW_HYPOTHESIS',None),FixtureGrant(self.b,'NEW_HYPOTHESIS',None),FixtureGrant(self.e,'EQUIVALENT_OBSERVATION',self.a),FixtureGrant(self.far,'EQUIVALENT_OBSERVATION',self.a))
        self.g=Gate(init(),self.r,(self.a,self.b,self.e,self.far),self.grants)
    def stage(self,o,j,**kw):return self.g.process(self.g.owner,o,self.grants[j],**kw)
    def pending(self,fn,reason):
        before=self.g.snapshot();x=fn()
        self.assertEqual(x['status'],'PENDING');self.assertEqual(x['reason'],reason);self.assertEqual(before,self.g.snapshot())
    def test_equal_geometry_distinct_hypotheses_require_explicit_grant(self):
        self.assertEqual(self.stage(self.a,0)['status'],'APPEND')
        self.pending(lambda:self.g.process(self.g.owner,self.b,None),'NO_EXPLICIT_CURRENT_FIXTURE_GRANT')
        self.assertEqual(self.stage(self.b,1)['status'],'APPEND')
        self.assertEqual(len(self.g.rows),2)
        self.assertTrue(torch.equal(self.g.owner.w_ca3_attractors[0],self.g.owner.w_ca3_attractors[1]))
        self.assertEqual(self.g.read(self.a)['row'],0);self.assertEqual(self.g.read(self.b)['row'],1)
        self.assertTrue(all(self.g.read(o)['trace_status']=='no_authority' for o in (self.a,self.b)))
    def test_equivalent_requires_same_row_no_extra_rows_and_replay(self):
        self.assertEqual(self.stage(self.a,0)['status'],'APPEND')
        self.assertEqual(self.stage(self.e,2)['status'],'MERGE')
        before=self.g.snapshot();self.assertEqual(self.stage(self.e,2)['status'],'REPEAT');self.assertEqual(before,self.g.snapshot())
        self.pending(lambda:self.stage(self.far,3),'SOURCE_EQUIVALENT_BUT_NATIVE_GEOMETRY_NOT_MERGE')
        self.assertEqual(len(self.g.rows),1)
        self.assertTrue(self.g.read(self.far)['authority'] or self.g.read(self.far)['row'] is None)
        self.assertIsNone(self.g.read(self.far)['actual_input_transformed_row'])
    def test_copy_foreign_and_rollback(self):
        self.pending(lambda:self.g.process(self.g.owner,dataclasses.replace(self.a),self.grants[0]),'NO_CURRENT_EXACT_OBSERVATION')
        self.pending(lambda:self.g.process(self.g.owner,self.a,dataclasses.replace(self.grants[0])),'NO_EXPLICIT_CURRENT_FIXTURE_GRANT')
        self.pending(lambda:self.g.process(init(),self.a,self.grants[0]),'FOREIGN_OR_CLOSED_OWNER')
        self.pending(lambda:self.stage(self.a,0,inject_failure=True),'INJECTED_STAGE_ROLLBACK')
        self.assertEqual(self.stage(self.a,0)['status'],'APPEND')
    def test_revoked_prior_and_version(self):
        self.assertEqual(self.stage(self.a,0)['status'],'APPEND')
        self.r.revoke(self.a.id)
        self.pending(lambda:self.stage(self.a,0),'NO_CURRENT_EXACT_OBSERVATION')
        self.pending(lambda:self.stage(self.e,2),'NO_CURRENT_PRIOR_EQUIVALENCE')
        self.assertFalse(self.g.read(self.e)['authority'])
        self.assertEqual(self.stage(self.b,1)['status'],'APPEND')
        self.r.add(dataclasses.replace(self.b.receipt,revision=1,occurrence_id='b-new-version'))
        self.pending(lambda:self.stage(self.b,1),'NO_CURRENT_EXACT_OBSERVATION')
    def test_coherent_wrong_equivalence_and_new_duplicate(self):
        for grant,reason in ((FixtureGrant(self.e,'EQUIVALENT_OBSERVATION',self.b),'NO_CURRENT_PRIOR_EQUIVALENCE'),
                             (FixtureGrant(self.e,'NEW_HYPOTHESIS',None),'NEW_EVENT_DOES_NOT_IMPLY_NEW_HYPOTHESIS')):
            g=Gate(init(),self.r,(self.a,self.b,self.e),(self.grants[0],self.grants[1],grant))
            self.assertEqual(g.process(g.owner,self.a,self.grants[0])['status'],'APPEND')
            self.assertEqual(g.process(g.owner,self.b,self.grants[1])['status'],'APPEND')
            before=g.snapshot();x=g.process(g.owner,self.e,grant)
            self.assertEqual(x['reason'],reason);self.assertEqual(before,g.snapshot())
if __name__=='__main__':unittest.main(verbosity=2)
