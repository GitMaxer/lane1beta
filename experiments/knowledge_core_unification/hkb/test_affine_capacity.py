"""Detached affine capacity codec regressions."""
import unittest
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hkb.affine_capacity import AffineMemory,_generation
from experiments.knowledge_core_unification.hkb.bound_world import world,record
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe,values
from experiments.knowledge_core_unification.hkb.joint import factual

class AffineCapacityTests(unittest.TestCase):
    def test_explicit_modes_and_exact_facts(self):
        for width in (256,512):
            w=world(9491,48);stock=Memory.acquire(w.body,('sense',),width=width)
            for mode in ('redundant','balanced','dense'):
                a=AffineMemory.acquire(w.body,('sense',),width=width,mode=mode)
                self.assertTrue(a.current() and a.content_current())
                self.assertNotEqual(a.generation,stock.generation)
                self.assertFalse(hasattr(a,'pages'))
                for block in a.blocks:
                    decoded=block.decode(a.seed)
                    for slot in block.slots:
                        f=factual(w.body,_probe(slot.key)).paired
                        np.testing.assert_allclose(values(decoded[slot.key]),values(f),atol=1e-8,rtol=0)
                key=a.blocks[0].slots[0].key
                self.assertEqual(a.recover(key)[0],'recovered')
            with self.assertRaises(TypeError):AffineMemory.acquire(w.body,('sense',),width=width)
            with self.assertRaises(ValueError):AffineMemory.acquire(w.body,('sense',),width=width,mode='unknown')
            with self.assertRaises(ValueError):replace(a,mode='unknown')

    def test_revision_and_rehashed_valid_geometry_forgery(self):
        for width in (256,512):
            w=world(9491,48);a=AffineMemory.acquire(w.body,('sense',),width=width,mode='dense')
            block=a.blocks[0];slot=block.slots[0];key=slot.key
            old=a.recover(key)[1];_,lev,_=old.rows[0]
            diff=np.zeros(4*slot.mask.bit_count());diff[3]=(1 if lev<63 else -1)/63.
            fake=replace(block,payload=(block.vector+slot.columns(width,a.seed)@diff).astype('<f8').tobytes())
            self.assertIsNotNone(fake.decode(a.seed))
            changed=replace(a,blocks=(fake,)+a.blocks[1:]);self.assertEqual(changed.recover(key)[0],'interference')
            forged=replace(changed,generation=_generation(a.owner,a.predicates,a.width,a.seed,a.mode,changed.blocks))
            self.assertTrue(forged.content_current());self.assertEqual(forged.recover(key)[0],'interference')
            self.assertEqual(forged.refresh(),a)
            # Other block changes: the forged old block must not be reused.
            other=a.blocks[-1].slots[-1].key[5]
            otherstate={k:tuple(np.roll(p,1)) for k,p in w.states[other].items()}
            record(w.body,'obs-'+other,other,otherstate,1)
            self.assertEqual(forged.refresh(),a.refresh())
            a=a.refresh()
            who=key[5];new={k:tuple(np.roll(p,1)) for k,p in w.states[who].items()}
            record(w.body,'obs-'+who,who,new,1);self.assertEqual(a.recover(key)[0],'stale')
            fresh=a.refresh();self.assertEqual(fresh,AffineMemory.acquire(w.body,('sense',),width=width,mode='dense'))
            self.assertEqual(fresh.recover(key)[0],'recovered')
            pin=record(w.body,'obs-'+who,who,new,2)[0];w.body.revoke(pin)
            self.assertEqual(fresh.refresh().recover(key)[0],'missing')

    def test_singleton_mode_cap(self):
        w=world(9491,1);who='held-0';record(w.body,'obs-'+who,who,{i:(0.,1.,0.) for i in range(64)},1)
        with self.assertRaises(ValueError):AffineMemory.acquire(w.body,('sense',),width=256,mode='balanced')
        a=AffineMemory.acquire(w.body,('sense',),width=256,mode='dense')
        self.assertEqual(a.recover(a.blocks[0].slots[0].key)[0],'recovered')
