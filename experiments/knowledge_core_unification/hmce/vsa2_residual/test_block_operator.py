"""Independent block-copy/context-memory contract fixtures (pure NumPy)."""
import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair
from .block_operator import learn_block_theta,BlockMemory,SCHEMA


class BlockTests(unittest.TestCase):
    def make(self):
        rng=np.random.default_rng(814151)
        a=rng.normal(size=(4,2,64));b=rng.normal(size=(4,2,64))
        def rows(op,split,j,n,ambiguous=False):
            out=[]
            for i in range(n):
                names=rng.normal(size=(2,64))
                if ambiguous:names[1]=names[0]
                x=np.concatenate((names,a[j])).ravel()
                y=np.concatenate((names[::-1],a[j] if op=='swap' else b[j])).ravel()
                g=f'{op}:{split}:{j}:{i}'
                out.append(Pair(str(j),op,g,g,0,x,y))
            return out
        return rows

    def basis(self,rows,op):
        fit=rows(op,'basis',0,8)+rows(op,'basis',1,8)
        val=rows(op,'select',0,4)+rows(op,'select',1,4)
        return learn_block_theta(fit,val,op,schema=SCHEMA),fit,val

    def test_exact_learned_copy_on_new_context(self):
        rows=self.make();theta,fit,val=self.basis(rows,'swap')
        self.assertEqual(theta.assignment,(1,0,2,3))
        mem=BlockMemory(theta)
        for p in rows('swap','M',0,8)+rows('swap','M',1,8):
            self.assertIsNotNone(mem.acquire(p,schema=SCHEMA))
        self.assertEqual(len(mem.certify(rows('swap','MV',0,4)+rows('swap','MV',1,4),schema=SCHEMA)),1)
        p=rows('swap','test',2,1)[0];r=mem.read(p.x,schema=SCHEMA)
        np.testing.assert_array_equal(r.vector,p.y)
        self.assertFalse(r.execution_permitted);self.assertIsNone(r.witnessed)
        self.assertEqual(mem.read(p.x,schema=SCHEMA,cue_origin='inferred').cue_origin,'inferred')
        with self.assertRaises(ValueError):mem.read(p.x,schema='unknown')
        with self.assertRaises(ValueError):mem.read(p.x,schema=SCHEMA,cue_origin='external')
        with self.assertRaises(AttributeError):mem.theta=theta
        with self.assertRaises(ValueError):r.vector[0]=1.

    def test_context_disjoint_update_and_conflict(self):
        rows=self.make();theta,_,_=self.basis(rows,'voice')
        self.assertEqual(theta.assignment,(1,0,-1,-1))
        mem=BlockMemory(theta)
        for p in rows('voice','M',0,4):mem.acquire(p,schema=SCHEMA)
        self.assertEqual(len(mem.certify(rows('voice','MV',0,3),schema=SCHEMA)),1)
        a=rows('voice','held',0,1)[0];b=rows('voice','held',1,1)[0]
        old=mem.read(a.x,schema=SCHEMA)
        self.assertIsNone(mem.read(b.x,schema=SCHEMA).vector)
        x=a.x.copy();x[-1]+=1e-10
        self.assertIsNone(mem.read(x,schema=SCHEMA).vector)
        for p in rows('voice','M',1,4):mem.acquire(p,schema=SCHEMA)
        self.assertEqual(len(mem.certify(rows('voice','MV',1,3),schema=SCHEMA)),1)
        np.testing.assert_array_equal(mem.read(b.x,schema=SCHEMA).vector,b.y)
        self.assertEqual(mem.read(a.x,schema=SCHEMA).memory_pin,old.memory_pin)
        p=rows('voice','bad',0,1)[0];y=p.y.copy();y[-1]+=1.
        bad=Pair(p.context,p.role,p.group,p.source,0,p.x,y)
        pin=mem.acquire(bad,schema=SCHEMA);self.assertIsNotNone(pin)
        self.assertEqual(mem.certify(rows('voice','bad-val',0,3),schema=SCHEMA),())
        self.assertIsNone(mem.read(a.x,schema=SCHEMA).vector)
        self.assertIsNotNone(mem.read(b.x,schema=SCHEMA).vector)
        self.assertTrue(mem.revoke(pin))
        self.assertIsNone(mem.acquire(bad,schema=SCHEMA))
        # Same source and group, monotone revision, correct context content.
        new=Pair(p.context,p.role,p.group,p.source,1,p.x,p.y)
        self.assertIsNotNone(mem.acquire(new,schema=SCHEMA))
        self.assertEqual(len(mem.certify(rows('voice','new-val',0,3),schema=SCHEMA)),1)
        np.testing.assert_array_equal(mem.read(a.x,schema=SCHEMA).vector,a.y)

    def test_provenance_split_ambiguous_copy_and_schema(self):
        rows=self.make();theta,fit,val=self.basis(rows,'swap')
        mem=BlockMemory(theta)
        self.assertIsNone(mem.acquire(fit[0],schema=SCHEMA))
        self.assertIsNone(mem.acquire(val[0],schema=SCHEMA))
        with self.assertRaises(ValueError):learn_block_theta(fit,fit,'swap',schema=SCHEMA)
        with self.assertRaises(ValueError):learn_block_theta(fit,val,'swap',schema='untyped')
        p=rows('swap','M',0,1)[0]
        bad=Pair(p.context,p.role,p.group,p.source,p.revision,p.x,p.y,'inferred')
        with self.assertRaises(ValueError):mem.acquire(bad,schema=SCHEMA)
        self.assertIsNotNone(mem.acquire(p,schema=SCHEMA))
        self.assertIsNone(mem.acquire(p,schema=SCHEMA))
        amb=rows('swap','amb',0,8,True)+rows('swap','amb',1,8,True)
        av=rows('swap','ambv',0,4,True)+rows('swap','ambv',1,4,True)
        self.assertIsNone(learn_block_theta(amb,av,'swap',schema=SCHEMA))


if __name__=='__main__':unittest.main()
