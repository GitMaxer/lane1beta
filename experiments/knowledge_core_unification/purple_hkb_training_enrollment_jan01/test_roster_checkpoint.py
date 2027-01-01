import unittest,hashlib,copy
from .roster_checkpoint import roster_pack,roster_unpack,pack,unpack,b64,un64
from ..hkb.contract import encode,decode
from ..purple_hkb_checkpoint_jan01.checkpoint import digest

def ids(n):return tuple(sorted(hashlib.sha256(str(i).encode()).hexdigest()for i in range(n)))
class RosterTests(unittest.TestCase):
    def test_exact_overlap_disjoint_and_sparse(self):
        x=ids(300)
        for groups in ((x[:224],x[:288]),(x[:100],x[100:]),(x[::2],x[1::3],x[::7])):
            h=tuple(''.join(v)for v in groups);z=roster_pack(h);self.assertEqual(roster_unpack(z),h);self.assertLess(len(encode(z)),sum(map(len,h)))
    def test_strict_tail_count_and_corrupt(self):
        x=ids(9);h=(''.join(x[:3]),''.join(x));z=roster_pack(h)
        a=copy.deepcopy(z);a['counts'][0]+=1;self.assertRaises(ValueError,roster_unpack,a)
        a=copy.deepcopy(z);b=bytearray(un64(a['planes'][0],2));b[-1]|=128;a['planes'][0]=b64(bytes(b));self.assertRaises(ValueError,roster_unpack,a)
        self.assertRaises(ValueError,roster_pack,(''.join(reversed(x)),));self.assertRaises(ValueError,roster_pack,(''.join(x+(x[0],)),))
    def test_transport_bound_restore_and_pin(self):
        x=ids(300);v=dict(version='purple.hkb-branch-checkpoint.v1',body={'journal':[]},old={'members':''.join(x[:224])},new={'members':''.join(x[:288])});inner=encode(v);r=pack(inner,expected_sha256=digest(inner));o,h=unpack(r,expected_sha256=digest(r));self.assertEqual((o,h),(inner,digest(inner)));self.assertLess(len(r),len(inner))
        self.assertRaises(ValueError,unpack,r,expected_sha256='0'*64)
        v=decode(r,len(r));v['inner_sha']='0'*64;bad=encode(v);self.assertRaises(ValueError,unpack,bad,expected_sha256=digest(bad))
if __name__=='__main__':unittest.main()
