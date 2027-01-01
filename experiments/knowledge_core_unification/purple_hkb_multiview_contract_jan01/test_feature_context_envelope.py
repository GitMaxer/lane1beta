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
if __name__=='__main__':unittest.main()
