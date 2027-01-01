import unittest
from ..purple_hkb_triple_route_jan01.routes import HIDDEN,pack_layout
from .gate import pack,unpack,META,ORDINARY_ROW,whole_map,whole_bytes,clear_parents,whole_raw
class Codec(unittest.TestCase):
    def rows(self):
        r=HIDDEN[0];a=(0,r,0,1,8,16,16,0.,0.,b'a'*32,b'b'*32,b'c'*32,b'd'*32,1);b=(0,r,1,1,8,16,16,0.,0.,b'e'*32,b'f'*32,b'g'*32,b'd'*32,1);return a,b,pack_layout([r]+[0]*7)
    def test_exact_intern_and_rematerialize(self):
        a,b,l=self.rows();p=pack((a,b));self.assertEqual(len(p),2*ORDINARY_ROW.size-32);self.assertEqual(unpack(p,l),(a,b))
        q=pack((b,));self.assertEqual(len(q),ORDINARY_ROW.size);self.assertEqual(unpack(q,l),(b,))
        c=b[:12]+(b'z'*32,b[13]);self.assertEqual(len(pack((a,c))),2*ORDINARY_ROW.size)
    def test_reject_reference_tamper(self):
        a,b,l=self.rows();p=bytearray(pack((a,b)));p[ORDINARY_ROW.size+2]=0
        with self.assertRaises((ValueError,TypeError)):unpack(bytes(p),l)
        p=bytearray(pack((a,b)));p[ORDINARY_ROW.size+META.size-1]=128|2|1
        with self.assertRaises((ValueError,TypeError)):unpack(bytes(p),l)
        with self.assertRaises((ValueError,TypeError)):unpack(pack((a,b))[:-1],l)
    def test_whole_metadata_local_clear(self):
        d={0:b'a'*32,7:b'z'*32};raw=whole_bytes(d);self.assertEqual(whole_map(raw),d);self.assertEqual(whole_map(clear_parents(raw,{0})),{7:b'z'*32})
        with self.assertRaises((ValueError,TypeError)):whole_map(raw+raw[:33])
        a,b,l=self.rows();p=pack((a,b),raw);self.assertEqual(unpack(p,l),(a,b));self.assertEqual(len(p),2*ORDINARY_ROW.size-32+1+len(raw))
        class S:pass
        s=S();s.table=p;s.layout=l;self.assertEqual(whole_raw(s),raw)
        with self.assertRaises((ValueError,TypeError)):unpack(pack((a,b))+b'\xff',l)
if __name__=='__main__':unittest.main()
