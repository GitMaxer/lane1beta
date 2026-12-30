import os,tempfile,unittest
from pathlib import Path
import torch
from fast_compact_tdr import FastTDRWindow,E
from tdr_compile_archive import save,load
@unittest.skipUnless(os.environ.get('ORANGE_BPE_ASSETS'),'actual BPE assets')
class Archive(unittest.TestCase):
 def test_exact_and_refuse(self):
  a=Path(os.environ['ORANGE_BPE_ASSETS']);e=E(str(a/'vocab.json'),str(a/'merges.txt'),seed=37);ids=(0,12,40,198,257,1883,2048,5000,50256);w=FastTDRWindow(e,ids)
  with tempfile.TemporaryDirectory()as d:
   p=Path(d)/'archive';sha,size=save(w,e,p);self.assertEqual(size,p.stat().st_size)
   with self.assertRaises((ValueError,FileExistsError)):save(w,e,p)
   e2=E(str(a/'vocab.json'),str(a/'merges.txt'),seed=37);z=load(p,e2,sha);self.assertEqual(z.packed,w.packed);q=e.project_token_to_cortex(12);x=((q,[12,40],{'budget':3}),);self.assertEqual(w.query(e,x)[0],z.query(e2,x)[0]);e2.w_proj[0,0]+=1
   with self.assertRaises(ValueError):load(p,e2,sha)
   raw=p.read_bytes();p.write_bytes(raw[:-1]+bytes([raw[-1]^1]))
   with self.assertRaises(ValueError):load(p,e,sha)
   p.write_bytes(raw[:len(raw)//2])
   with self.assertRaises(ValueError):load(p,e,sha)
   z.close()
  w.close()
