import unittest,numpy as np
from pole_sdr_codec import Row,encode,decode,role_pack,role_unpack
from octonion_extension import action
import io
class Test(unittest.TestCase):
    def row(self):
        a=np.zeros(64,np.float32);a[:24]=np.arange(1,25,dtype=np.float32);a/=np.linalg.norm(a);a[24::2]=-0.
        q=action(a,5);p=q.copy();s=np.zeros(2048,np.float32);s[5]=.95;s[100]=1.2;s[9]=-0.
        return Row(("scope","giver","person","Mia"),a,q,p,s,())
    def test_exact(self):
        r=self.row();blob,m=encode([r,r]);d=decode(blob);self.assertEqual(m["chart_poles"],2);self.assertEqual(m["palette_values"],3)
        for k,p,s in d:
            self.assertEqual(k,r.key);self.assertEqual(p.tobytes(),r.pole.tobytes());self.assertEqual(s.tobytes(),r.sdr.tobytes())
    def test_raw_fallback(self):
        r=self.row();p=r.pole.copy();p[0]+=.001
        rr=Row(r.key,r.anchor,r.geometry,p,r.sdr,())
        blob,m=encode([rr]);self.assertEqual(m["raw_poles"],1);self.assertEqual(decode(blob)[0][1].tobytes(),p.tobytes())
    def test_corruption(self):
        r=self.row();blob,_=encode([r]);v=bytearray(blob);v[-1]^=1
        with self.assertRaises((ValueError,IndexError)):decode(bytes(v))
        with self.assertRaises(ValueError):decode(blob[:-1])
        with self.assertRaises(ValueError):decode(blob+b"x")
    def test_sign_zero(self):
        r=self.row();self.assertEqual(role_unpack(io.BytesIO(role_pack(r.anchor))).tobytes(),r.anchor.tobytes())
    def test_explicit_extra(self):
        r=self.row();q=r.geometry.copy();q[0]+=.01;rr=Row(r.key,r.anchor,q,q,r.sdr,())
        blob,m=encode([rr]);self.assertEqual(m["explicit_geometry"],1);self.assertEqual(decode(blob)[0][1].tobytes(),q.tobytes())
if __name__=="__main__":unittest.main()
