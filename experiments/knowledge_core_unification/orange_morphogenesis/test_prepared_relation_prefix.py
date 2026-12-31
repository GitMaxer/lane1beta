import unittest
import numpy as np
from .typed_semantic_microzone import RelationAtlas,RelationSource,RelationMicrozone
from .prepared_relation_prefix import admit_prefix
from .typed_relation_composition import TypedRelationComposition
class TestPreparedPrefix(unittest.TestCase):
    def test_exact_candidates_and_stale(self):
        a=RelationAtlas(tuple(f'i{i}' for i in range(512)),('hypernym','part','antonym'),311,1024);s=RelationSource.observe('i0','a'*64,[(('hypernym','part','antonym')[i%3],f'i{i}') for i in range(1,100)]);widths=(128,256,512,1024)
        def scalar(z,role):
            for w in widths:
                x=z.hypotheses(role,w,expected_pin=z.pin());q=z.qualify(x,expected_pin=z.pin()) if x is not None else None
                if q is not None:return q
            return None
        for layout in ('joint','split'):
            z=RelationMicrozone(a,s,layout=layout);p=z.pin()
            for role in a._roles:self.assertEqual(admit_prefix(z,role,widths,expected_pin=p),scalar(z,role))
            q=z.revoke('part','i1',expected_pin=p,expected_source=s.digest());self.assertIsNone(admit_prefix(z,'part',widths,expected_pin=p));self.assertEqual(admit_prefix(z,'part',widths,expected_pin=q),scalar(z,'part'))
        o=TypedRelationComposition(a,[s],widths=widths,prepared_prefix=False);p=TypedRelationComposition(a,[s],widths=widths,prepared_prefix=True);x=o.query('i0',('hypernym',),expected_pin=o.pin());y=p.query('i0',('hypernym',),expected_pin=p.pin());self.assertEqual(x.paths,y.paths);self.assertEqual(x.witnesses,y.witnesses);self.assertEqual(x.status,y.status);self.assertNotEqual(o.pin(),p.pin())
    def test_tied_boundary_refused(self):
        a=RelationAtlas(('i0','i1','i2'),('r',),312,1);z=RelationMicrozone(a,RelationSource.observe('i0','a'*64,[('r','i1'),('r','i2')]));q=z.hypotheses('r',1,expected_pin=z.pin());self.assertEqual(admit_prefix(z,'r',(1,),expected_pin=z.pin()),z.qualify(q,expected_pin=z.pin()))
