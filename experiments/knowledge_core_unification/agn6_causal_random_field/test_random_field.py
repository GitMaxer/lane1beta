import json
import random
import unittest
import numpy as np
from random_field import Field, Stream, address, philox, M0, M1, W0, W1, MASK, quantile_table, TABLE_SHA, table_sha


def scalar_oracle(c, seed):
    c = list(c)
    k0, k1 = seed & MASK, seed >> 32
    for _ in range(10):
        p0, p1 = M0 * c[0], M1 * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & MASK,
             (p0 >> 32) ^ c[3] ^ k1, p0 & MASK]
        k0, k1 = (k0 + W0) & MASK, (k1 + W1) & MASK
    return c


class FieldTests(unittest.TestCase):
    def test_known_vector(self):
        self.assertEqual(list(philox(0,0,0,0,0,0)),
                         [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8])

    def test_oracle(self):
        rng = random.Random(12)
        for _ in range(128):
            root, tick, zone, block = (rng.getrandbits(b) for b in (64,64,24,32))
            stream = rng.choice(list(Stream))
            want = scalar_oracle(address(stream, zone, tick, block), root)
            got = Field(root).words((4,), stream, zone, tick, offset=4*block)
            np.testing.assert_array_equal(want, got)

    def test_address_injection(self):
        keys = [address(s,z,t,i) for s in Stream for z in (0,1,2**24-1)
                for t in (0,1,2**32,2**64-1) for i in (0,1,2**32-1)]
        self.assertEqual(len(keys),len(set(keys)))
        f=Field(123)
        blocks = [tuple(f.words((4,),s,z,t,offset=4*i)) for s in Stream
                  for z in (0,1,2**24-1) for t in (0,1,2**32,2**64-1)
                  for i in (0,1,2**32-1)]
        self.assertEqual(len(blocks),len(set(blocks)))

    def test_chunk_skip_replay(self):
        f=Field(2**64-1)
        want=f.words((101,),Stream.SOMATIC_OU,7,2**32+9,offset=3)
        f.words((99,),Stream.BACKGROUND,7,2**32+9)
        f.words((33,),Stream.SOMATIC_OU,3,2**32+9)
        g=Field.from_state(json.loads(json.dumps(f.state())))
        cut=[0,1,5,16,42,101]
        got=np.concatenate([g.words((b-a,),Stream.SOMATIC_OU,7,2**32+9,offset=3+a)
                            for a,b in zip(cut,cut[1:])])
        np.testing.assert_array_equal(want,got)
        self.assertEqual(f.words((0,2),Stream.BACKGROUND,0,0).shape,(0,2))

    def test_bounds_and_state(self):
        f=Field(0)
        for s,z,t,off,n in [(1,0,0,0,1),(Stream.BACKGROUND,-1,0,0,1),
                            (Stream.BACKGROUND,2**24,0,0,1),
                            (Stream.BACKGROUND,0,2**64,0,1),
                            (Stream.BACKGROUND,0,0,2**34-1,2)]:
            with self.assertRaises(ValueError):
                f.words((n,),s,z,t,offset=off)
        for bad in [True,-1,2**64]:
            with self.assertRaises(ValueError): Field(bad)
        for key,val in [('version','other'),('root_seed','00'),('normal_table_sha256','bad')]:
            with self.assertRaises(ValueError):Field.from_state(dict(f.state(),**{key:val}))

    def test_table(self):
        q=quantile_table()
        self.assertEqual(table_sha(),TABLE_SHA)
        self.assertFalse(q.flags.writeable)
        np.testing.assert_array_equal(q,-q[::-1])
        self.assertTrue(np.all(np.diff(q)>0))
        self.assertLess(abs(float(np.var(q.astype(float)))-1),3e-5)
        self.assertGreater(float(q[-1]),4.3)
        f=Field(51)
        w=f.words((103,),Stream.SOMATIC_OU,2,9)
        np.testing.assert_array_equal(f.normal((103,),Stream.SOMATIC_OU,2,9),q[w>>16])
        u=f.uniform((103,),Stream.BACKGROUND,2,9)
        self.assertEqual(u.dtype,np.float32)
        self.assertTrue(((u>=0)&(u<1)).all())

    def test_torch_bit_parity(self):
        try: import torch
        except ImportError: self.skipTest("torch unavailable")
        f=Field(2**64-871)
        for d in (["cpu","cuda"] if torch.cuda.is_available() else ["cpu"]):
            for fn,s in [(f.words,Stream.BACKGROUND),(f.uniform,Stream.BACKGROUND),
                         (f.normal,Stream.SOMATIC_OU)]:
                kw=dict(shape=(3,37),stream=s,zone=9,tick=2**63+123,offset=511)
                np.testing.assert_array_equal(fn(**kw),fn(**kw,device=d).cpu().numpy())


if __name__=="__main__": unittest.main()
