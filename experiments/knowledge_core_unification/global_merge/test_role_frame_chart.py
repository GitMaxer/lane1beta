import unittest
from dataclasses import replace
import numpy as np
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge,ScopeCheck
from ..hmce.vsa2_projector.scope_contrast import ContrastPair
from ..hmce.vsa2_projector.test_scope_microfield import point,pin
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from .role_frame_chart import RoleObservation,fit_role_chart,route_frame_role

class RoleFrameTests(unittest.TestCase):
    def fixture(self):
        fit=tuple(ContrastPair(f'g{i}','local',pin(f'p{i}'),pin(f'n{i}'),(point(10),),(point(12),)) for i in range(2))
        checks=(ScopeCheck('c1',pin('c1'),'local',(point(10),)),ScopeCheck('c2',pin('c2'),None,(point(12),)))
        z=ScopeKnowledge();k,_=z.extend(fit,checks,expected_digest=z.digest())
        evidence=tuple(RoleObservation(f'r{i}',pin(f'r{i}'),'local',1,(point(10),)) for i in range(2))
        cal=(RoleObservation('rc',pin('rc'),'local',1,(point(10),)),)
        return k,evidence,cal
    def test_role_chart_independent_cal_and_source(self):
        k,fit,cal=self.fixture();chart=fit_role_chart(k,fit,cal)
        x=np.eye(64)[[0,10,1]];spans=((0,1),(2,3));source=pin('read')
        rec=ContextReceipt.from_observation('scope',source,x,spans)
        def read(chart=chart,r=rec,v=x):
            return route_frame_role(chart,v,spans,r,expected_chart_pin=chart.digest(),
                       expected_source_sha=source,context_map=(('local','scope'),))
        q=read()
        self.assertEqual((q.status,q.actor,q.vector.shape),('candidate',1,(256,)))
        self.assertFalse(q.execution_permitted);self.assertIsNone(q.witnessed)
        self.assertEqual(read(r=replace(rec,origin='inferred')).status,'independent_context_required')
        self.assertEqual(read(r=replace(rec,context='other')).status,'scope_disagreement')
        self.assertEqual(read(v=np.eye(64)[[0,12,1]]).status,'source_view_mismatch')
        # Contradictory independent calibration disqualifies the frame.
        conflict=cal+(RoleObservation('bad',pin('bad'),'local',0,(point(10),)),)
        self.assertEqual(read(chart=fit_role_chart(k,fit,conflict)).status,'unknown_orientation')
        with self.assertRaises(ValueError):fit_role_chart(k,fit,cal+fit)
