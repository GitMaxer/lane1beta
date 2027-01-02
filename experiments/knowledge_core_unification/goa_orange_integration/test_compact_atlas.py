import json,unittest
from hashlib import sha256
from ..goa_orange.test_cross_space import world
from ..goa_orange.cross_space import align
from .atlas_query import rank_atlas_batch
from .compact_atlas import compact,restore,naive_bytes,_encode

class TestCompact(unittest.TestCase):
    def setUp(self):
        b,_,a,f,c,h,*_=world(width=4);m=align(a,'left','right',fit_anchors=f,validation_anchors=c,tolerance=1e-8).candidate
        self.batch=rank_atlas_batch(b,a,m,h,h)

    def test_exact_restore_and_compression(self):
        wire=compact(self.batch);self.assertEqual(restore(wire),self.batch);self.assertLess(len(wire),naive_bytes(self.batch))
        self.assertFalse(restore(wire).execution_permitted)

    def test_damage_refuses(self):
        d=json.loads(compact(self.batch));d['payload']['calls']+=1
        with self.assertRaises(ValueError):restore(_encode(d))

    def test_recomputed_checksum_is_not_permission(self):
        d=json.loads(compact(self.batch));d['payload']['execution_permitted']=True;d['sha256']=sha256(_encode(d['payload'])).hexdigest()
        with self.assertRaises(ValueError):restore(_encode(d))

    def test_bad_common_lineage_refuses(self):
        d=json.loads(compact(self.batch));d['payload']['common_pins']=[9999];d['sha256']=sha256(_encode(d['payload'])).hexdigest()
        with self.assertRaises(ValueError):restore(_encode(d))

    def test_out_of_bounds_reference(self):
        d=json.loads(compact(self.batch));d['payload']['queries'][0][1][0][0]=9999;d['sha256']=sha256(_encode(d['payload'])).hexdigest()
        with self.assertRaises(ValueError):restore(_encode(d))

if __name__=='__main__':unittest.main()
