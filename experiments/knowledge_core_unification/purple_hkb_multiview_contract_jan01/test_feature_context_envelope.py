"""Small protocol controls. Real source lifecycle is separately benchmarked."""
import unittest
from feature_context_coordinator import normalized_feature

def body(derived='current'):
    cut=[3,'generation','directory']
    b=dict(owner='test-owner',epoch=cut[0],generation=cut[1],source_directory=cut[2])
    return dict(source_state=cut,source_authority=False,execution_permitted=False,
                source_reads=[],factor_resonances=[],role_path_resonances=[],domain_hypotheses=None,
                feature_local=None,derived_status=derived,scope_router=dict(binding=b,source_authority=False,execution_permitted=False,rows=[],status='derived_unavailable'if derived=='derived_unavailable'else'no_requests'))

class Envelope(unittest.TestCase):
    def test_explicit_derived_unavailable(self):
        x=body('derived_unavailable');z=normalized_feature(x,'test-owner')
        self.assertEqual(z['blue'],[]);self.assertEqual(z['yellow'],[])
        self.assertEqual(z['uncertainty'][0]['status'],'derived_unavailable')
        self.assertIsNone(z['uncertainty'][0]['probability'])
        x['scope_router']['rows']=[{}]
        self.assertRaises(ValueError,normalized_feature,x,'test-owner')
    def test_standalone_read_empty_inputs(self):
        z=normalized_feature(body(),'test-owner')
        self.assertEqual(z['blue'],[]);self.assertEqual(z['yellow'],[]);self.assertEqual(z['uncertainty'],[])
    def test_foreign_or_mixed_scope_cut(self):
        x=body()
        self.assertRaises(ValueError,normalized_feature,x,'alien-owner')
        x['scope_router']['binding']['epoch']=4
        self.assertRaises(ValueError,normalized_feature,x,'test-owner')
    def test_ambiguous_never_chosen(self):
        x=body();row=dict(route_status='ambiguous_actual_prefixes',candidates=[{},{}],chosen={},source_authority=False,execution_permitted=False,uncertainty=dict(probability=None))
        # Nonempty forgery must be rejected before attempting to interpret it.
        x['scope_router']['rows']=[row]
        for forged in ({},{'status':'hypothesis'},False,0):
            row['chosen']=forged
            self.assertRaises(ValueError,normalized_feature,x,'test-owner')
    def test_hypothesis_cannot_claim_ordinal(self):
        x=body();binding=x['scope_router']['binding'];row=dict(result=dict(status='hypothesis',feature=8),model={'digest':'hypothesis'},blue=dict(ordinal=1,confidence=None,source_authority=False,execution_permitted=False))
        x['feature_local']=dict(binding=binding,source_authority=False,execution_permitted=False,results=[row])
        self.assertRaises(ValueError,normalized_feature,x,'test-owner')
class CommitBoundary(unittest.TestCase):
    def test_runtime_failure_after_actual_source_cas_fails_closed(self):
        # Real persistent source journal and exact actual CAS; optional law
        # and role adapters deliberately stubbed to isolate the exception
        # boundary. Donor full feature-context benchmark covers their real
        # integration separately with ValueError fault injection.
        from types import SimpleNamespace
        from unittest.mock import patch
        import feature_context_coordinator as fc
        from experiments.knowledge_core_unification.purple_hkb_persistent_sole_jan01.test_gate import boot
        from experiments.knowledge_core_unification.purple_hkb_public_interface_jan01.test_interface import add
        w,b=boot(20719)
        class Law:
            retired=False
            def retire(self,reason):
                self.retired=True
                return dict(status='retired_explicit_requalification',reason=reason)
        m=object.__new__(fc.Coordinator);m.body=b;m.view=object()
        m.local=Law();m.scopes=(Law(),);m._scope_names=('isolated-fault',)
        m._scope_views=();m._mode='strict';m._derived_status='current'
        m.current_source=lambda:b._state();m._seal=lambda:None
        m.role=SimpleNamespace(sync_after_external=lambda:dict(source_replayed=False))
        before=b._state();n=len(b.owner._journal);ops=add(w)
        with patch.object(fc,'feature_delta',side_effect=RuntimeError('optional failure')),patch.object(fc,'View',side_effect=RuntimeError('cold optional failure')):
            result=m.write(ops)
        self.assertEqual(len(b.owner._journal),n+len(ops))
        self.assertEqual(b._state()[0],before[0]+len(ops))
        self.assertEqual(result['actual_receipt_mutations'],len(ops))
        self.assertFalse(result['source_replayed'])
        self.assertEqual(result['derived_status'],'derived_unavailable')
        self.assertTrue(m.local.retired and all(q.retired for q in m.scopes))
        self.assertIsNone(m.view)

if __name__=='__main__':unittest.main()
