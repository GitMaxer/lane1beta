import unittest,tempfile,hashlib
from pathlib import Path
from banked_archive_compact import Cursor,varint,encode_rows,decode_rows,pack_v1,unpack_v2,save_compact,load_compact
from banked_archive import snapshot
from banked_bipolar import BankedBipolar
class Compact(unittest.TestCase):
 def test_varint_path_and_invalid(self):
  for n in(0,127,128,4096,2**31-1,2**63-1):self.assertEqual(Cursor(varint(n)).vint(),n)
  for b in(b'\x80\x00',b'\x80'*10,b'\x81'):
   with self.assertRaises(ValueError):Cursor(b).vint()
  rows=[[[1,2],0,'a'*64],[[1,2,3],12,'b'*64],[[1,3],2,'c'*64]];self.assertEqual(decode_rows(Cursor(encode_rows(rows,True)),True),rows)
  with self.assertRaises(ValueError):encode_rows(rows[::-1],True)
  # valid row1=(1,2), row2=(1,3) encoded with nonmaximal prefix
  with self.assertRaises(ValueError):decode_rows(Cursor(b'\x02\x00\x02\x01\x02\x00\x00\x02\x01\x03\x00'),False)
 def test_roundtrip(self):
  p='1'*64;s=BankedBipolar(5,((32,32),)*4,32);s.insert((1,2),0,3);s.insert((1,2,5),0,8);s.retract((1,2),0,3,1);s.replace((1,2,5),0,8,2,7);old=snapshot(s,p)[0];new=pack_v1(old);self.assertEqual(unpack_v2(new,new[-32:].hex(),p),old)
  with tempfile.TemporaryDirectory()as d:
   f=Path(d)/'a';pin=save_compact(s,p,f);q=load_compact(f,pin,p);self.assertEqual(snapshot(q,p)[0],old)
   with self.assertRaises(ValueError):load_compact(f,pin,'2'*64)
   with self.assertRaises((ValueError,FileExistsError)):save_compact(s,p,f)
   f.write_bytes(new[:-33]+b'\x00'+new[-32:]);
   with self.assertRaises(ValueError):load_compact(f,pin,p)
