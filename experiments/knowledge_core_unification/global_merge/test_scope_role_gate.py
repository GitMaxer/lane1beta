import unittest
from dataclasses import replace
from ..hmce.vsa2_projector.scope_knowledge import ScopeKnowledge,ScopeCheck
from ..hmce.vsa2_projector.scope_contrast import ContrastPair
from ..hmce.vsa2_projector.test_scope_microfield import point,pin
from ..hmce.vsa2_residual.test_scoped_role_bridge import ScopedRoleTests
from ..hmce.vsa2_projector.scoped_orientation_bank import ContextReceipt
from .scope_role_gate import ScopeRoleGate

class ScopeGateTests(unittest.TestCase):
    def test_inferred_scope_requires_independent_concordant_source(self):
        bank,x,y,spans=ScopedRoleTests().make()
        fit=tuple(ContrastPair(f'g{i}','local',pin(f'p{i}'),pin(f'n{i}'),(point(10),),(point(12),)) for i in range(2))
        cal=(ScopeCheck('c1',pin('c1'),'local',(point(10),)),ScopeCheck('c2',pin('c2'),None,(point(12),)))
        z=ScopeKnowledge();k,_=z.extend(fit,cal,expected_digest=z.digest())
        gate=ScopeRoleGate(k,bank,(('local','scope'),))
        source=pin('read');rec=ContextReceipt.from_observation('scope',source,x,spans)
        model=bank.entries[0].model.digest()
        def read(r=rec,v=x,g=gate.digest(),m=model):
            return gate.read(v,spans,r,expected_gate_pin=g,expected_source_sha=source,expected_model_pin=m)
        q=read()
        self.assertEqual(q.status,'candidate');self.assertEqual(q.orientation.agent,0)
        self.assertIsNone(q.witnessed);self.assertFalse(q.execution_permitted)
        self.assertEqual(read(replace(rec,origin='inferred')).status,'independent_context_required')
        self.assertEqual(read(replace(rec,context='foreign')).status,'scope_disagreement')
        self.assertEqual(read(v=y).status,'scope_unknown')
        self.assertEqual(read(g='a'*64).status,'stale_gate')
        self.assertEqual(read(m='b'*64).status,'context_model_mismatch')
        self.assertIsNone(read(replace(rec,context='foreign')).orientation)
