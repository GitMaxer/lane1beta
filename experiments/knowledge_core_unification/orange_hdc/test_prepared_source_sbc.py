import unittest,numpy as np
from source_bound_sbc import transform,rank
from prepared_source_sbc import PreparedSourceSBC,source_pin
class Prepared(unittest.TestCase):
    def test_exact_snapshot_and_foreign(self):
        r=np.random.default_rng(138);rows=tuple(dict(episode_id=i,codes=tuple(tuple(map(int,x))for x in r.integers(0,64,(4,16))),key=('scope','giver','person',str(i%4),'north','partner'),salience=.5)for i in range(32))
        pin=source_pin(rows);p=PreparedSourceSBC.build(rows,pin,16,64)
        enc=[{**a,'codes':transform(a['codes'],a['key'],16,64,13101)}for a in rows]
        for a in rows:
            q=transform(a['codes'],a['key'],16,64,13101);exp=rank(q,enc,16,64)
            for mode in ('packed','bitmap','bitmap_strict'):
                z=p.query(a['codes'],a['key'],pin,p.history.snapshot_sha256,mode)[0]
                self.assertEqual([(i,s)for i,s,_ in z],exp)
        with self.assertRaises((ValueError,RuntimeError)):p.query(rows[0]['codes'],rows[0]['key'],'0'*64,p.history.snapshot_sha256)
        with self.assertRaises((ValueError,RuntimeError)):p.query(rows[0]['codes'],rows[0]['key'],pin,'0'*64)
