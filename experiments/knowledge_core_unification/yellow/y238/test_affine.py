import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory,_generation
from experiments.knowledge_core_unification.hkb.bound_world import world,record
from experiments.knowledge_core_unification.hkb.erasure import TANGENT
from experiments.knowledge_core_unification.hkb.superposition import values
from ..y225.walsh import layout_arrays,gram
from .affine import AffinePlan,tangent_gram,batch

class AffineTests(unittest.TestCase):
    def test_exact_tangent_and_actual_witnesses(self):
        w=world(11113,48)
        for width in (256,512):
            for mode in ('redundant','balanced','dense'):
                m=AffineMemory.acquire(w.body,('sense',),width=width,mode=mode);plans=tuple(AffinePlan.compile(m,b) for b in m.blocks);keys=tuple(s.key for b in m.blocks for s in b.slots)
                for block,p in zip(m.blocks,plans,strict=True):
                    self.assertIsNotNone(p);s,idx,off=layout_arrays(block,m.seed);G=gram(s,idx,off);self.assertTrue(np.array_equal(G,p.reconstruct(idx,width)))
                    A=np.column_stack([s.columns(width,m.seed) for s in block.slots]);At=(A.reshape(width,-1,4)@TANGENT).reshape(width,-1)
                    np.testing.assert_allclose(tangent_gram(G),At.T@At,atol=5e-14)
                q=keys+keys[:4]*2;result=batch(m,plans,q);self.assertEqual(result.witnesses,len(keys))
                for key,(status,f) in zip(q,result.rows,strict=True):
                    rs,rf=m.recover(key);self.assertEqual(status,rs);np.testing.assert_allclose(values(f),values(rf),atol=1e-10)
    def test_rehashed_forgery_is_not_fact(self):
        w=world(11117,24);m=AffineMemory.acquire(w.body,('sense',),mode='dense');b=m.blocks[0];slot=b.slots[0];key=slot.key;plan=tuple(AffinePlan.compile(m,b) for b in m.blocks)
        old=m.recover(key)[1];_,lv,_=old.rows[0];diff=np.zeros(4*slot.mask.bit_count());diff[3]=(1 if lv<63 else -1)/63
        fake=replace(b,payload=(b.vector+slot.columns(m.width,m.seed)@diff).astype('<f8').tobytes());self.assertIsNotNone(fake.decode(m.seed))
        changed=replace(m,blocks=(fake,)+m.blocks[1:]);self.assertEqual(batch(changed,plan,(key,)).rows[0][0],'interference')
        forged=replace(changed,generation=_generation(m.owner,m.predicates,m.width,m.seed,m.mode,changed.blocks));self.assertTrue(forged.content_current());self.assertEqual(batch(forged,plan,(key,)).rows[0][0],'interference')
        new={i:tuple(np.roll(p,1)) for i,p in w.states[key[5]].items()};record(w.body,'obs-'+key[5],key[5],new,1);self.assertEqual(batch(m,plan,(key,)).rows[0][0],'stale')
        newm=m.refresh();newp=tuple(AffinePlan.compile(newm,b) for b in newm.blocks);rr=batch(newm,newp,(key,)).rows[0];self.assertEqual(rr[0],'recovered')
        for i,_,p in rr[1].rows:np.testing.assert_allclose(p,new[i],atol=1e-10)

if __name__=='__main__':unittest.main()
