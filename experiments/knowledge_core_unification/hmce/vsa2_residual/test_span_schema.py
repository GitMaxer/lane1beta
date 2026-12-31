"""Ordered span schema is distinct from single-token mention schema."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair
from .block_operator import learn_block_theta,BlockMemory,SCHEMA,SPAN_SCHEMA


class SpanSchemaTests(unittest.TestCase):
    def test_explicit_schema_must_match_frozen_theta(self):
        rng=np.random.default_rng(814167)
        def rows(split,n):
            out=[]
            for i in range(n):
                x=rng.normal(size=(4,64))
                y=x[[1,0,2,3]]
                g=f'{split}:{i}'
                out.append(Pair(str(i%2),'swap',g,g,0,x.ravel(),y.ravel()))
            return out
        fit=rows('fit',16);val=rows('sel',12)
        a=learn_block_theta(fit,val,'swap',schema=SCHEMA)
        b=learn_block_theta(fit,val,'swap',schema=SPAN_SCHEMA)
        self.assertEqual(a.assignment,b.assignment)
        self.assertNotEqual(a.pin,b.pin)
        self.assertEqual(b.schema,SPAN_SCHEMA)
        mem=BlockMemory(b);r=rows('M',16)
        with self.assertRaises(ValueError):mem.acquire(r[0],schema=SCHEMA)
        for p in r:self.assertIsNotNone(mem.acquire(p,schema=SPAN_SCHEMA))
        v=rows('MV',12)
        with self.assertRaises(ValueError):mem.certify(v,schema=SCHEMA)
        self.assertEqual(len(mem.certify(v,schema=SPAN_SCHEMA)),1)
        p=rows('held',1)[0]
        np.testing.assert_array_equal(mem.read(p.x,schema=SPAN_SCHEMA).vector,p.y)
        with self.assertRaises(ValueError):mem.read(p.x,schema=SCHEMA)


if __name__=='__main__':unittest.main()
