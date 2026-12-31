import unittest
import numpy as np
from .typed_semantic_microzone import RelationAtlas,RelationSource,RelationMicrozone
from .typed_relation_composition import TypedRelationComposition
from .hierarchical_source_field import HierarchicalSourceField,RELW

class TestPackedAtlas(unittest.TestCase):
    def test_exact_rng_and_arbitrary_prefixes(self):
        for n in (19,8193):
            for w in (3,17,257):
                ids=tuple(map(str,range(n)));a=RelationAtlas(ids,RELW,17,w);b=RelationAtlas(ids,RELW,17,w,packed=True)
                self.assertEqual(a.pin,b.pin)
                self.assertEqual(b.key_storage_bytes,n*((w+7)//8))
                for r in RELW:self.assertTrue(np.array_equal(a._roles[r],b._roles[r]))
                self.assertTrue(np.array_equal(a.key_rows(slice(None)),b.key_rows(slice(None))))
                self.assertTrue(np.array_equal(a.key_rows([1,0,3],1,w),b.key_rows([1,0,3],1,w)))
                self.assertTrue(np.array_equal(a.contribution('hypernym','1'),b.contribution('hypernym','1')))
                bound=a.contribution('hypernym','1')
                for width in (1,w-1,w):
                    self.assertTrue(np.array_equal(a.scores(bound,'hypernym',width),b.scores(bound,'hypernym',width)))
                self.assertFalse(b.key_rows(1).flags.writeable)
                with self.assertRaises(ValueError):b.key_rows(1,1,w+1)
    def test_receipt_and_source_change(self):
        ids=tuple(map(str,range(40)));sources=(RelationSource.observe('0','a'*64,[('hypernym','1'),('hypernym','2')]),RelationSource.observe('1','b'*64,[('hypernym','3')]),RelationSource.observe('2','c'*64,[('hypernym','4')]))
        owners=[TypedRelationComposition(RelationAtlas(ids,RELW,5,1024,packed=p),sources,prepared_prefix=True,split_fallback=True,shard_fallback=True) for p in (False,True)]
        a,b=owners;self.assertEqual(a.pin(),b.pin())
        roles=('hypernym','hypernym');x=a.query('0',roles,expected_pin=a.pin());y=b.query('0',roles,expected_pin=b.pin());self.assertEqual(x,y);self.assertTrue(b.verify(x,expected_pin=b.pin()))
        fa,fb=map(HierarchicalSourceField,owners);hx=fa.read('0',expected_pin=a.pin(),mode='specific',width=1024);hy=fb.read('0',expected_pin=b.pin(),mode='specific',width=1024)
        self.assertEqual(hx.evidence,hy.evidence);self.assertTrue(np.array_equal(hx.field,hy.field));self.assertEqual(hx.field_pin,hy.field_pin)
        for o in owners:o.revoke('1','hypernym','3',expected_pin=o.pin(),expected_source=sources[1].digest())
        self.assertEqual(a.pin(),b.pin());self.assertFalse(b.verify(x,expected_pin=b.pin()));self.assertEqual(a.query('0',roles,expected_pin=a.pin()),b.query('0',roles,expected_pin=b.pin()))
        self.assertTrue(np.array_equal(fa.read('0',expected_pin=a.pin(),mode='specific',width=1024).field,fb.read('0',expected_pin=b.pin(),mode='specific',width=1024).field))

    def test_popcount_source_receipts(self):
        ids=tuple(map(str,range(180)));s=(RelationSource.observe('0','a'*64,[('similar',str(i)) for i in range(1,72)]),RelationSource.observe('100','b'*64,[('hypernym','101')]))
        owners=[TypedRelationComposition(RelationAtlas(ids,RELW,17,1024,packed=p,packed_popcount=c),s,prepared_prefix=True,split_fallback=True,shard_fallback=True) for p,c in ((False,False),(True,False),(True,True))]
        p=owners[0].pin();x=owners[0].query('0',('similar',),expected_pin=p,frontier_limit=256);self.assertEqual(len(x.paths),71)
        for o in owners:
            self.assertEqual(o.query('0',('similar',),expected_pin=p,frontier_limit=256),x)
            o.revoke('0','similar','1',expected_pin=p,expected_source=s[0].digest())
        q=owners[0].pin();x=owners[0].query('0',('similar',),expected_pin=q,frontier_limit=256)
        for o in owners:self.assertEqual(o.query('0',('similar',),expected_pin=q,frontier_limit=256),x)
