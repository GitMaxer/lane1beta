import dataclasses,hashlib,unittest
import numpy as np,torch
from capture_contract import Source,Step,capture,handoff
from full_utility import choose

def sh(x):return hashlib.sha256(x).hexdigest()
def make():
 rng=np.random.default_rng(42);n,d,v=8,16,31;W=torch.from_numpy(rng.normal(size=(d,v)).astype(np.float32));tokens=tuple(list(range(30))+[50256]);sources=[]
 for i in range(n):
  steps=[]
  for p,phase in enumerate(('ONSET','STOP')):
   x=rng.normal(size=d).astype(np.float32).tobytes();z=rng.normal(size=d).astype(np.float32).tobytes();target=i%5 if p==0 else 50256;y=tokens.index(target);e=-torch.softmax(torch.tensor(rng.normal(size=v).astype(np.float32)),dim=0);e[y]+=1.;raw=e.numpy().tobytes();steps.append(Step(f's{i}',f'p{i}-{p}',phase,target,x,sh(x),z,sh(z),raw,sh(raw),.1+.01*p))
  sources.append(Source(f's{i}',i//4,sh(str(i).encode()),*steps))
 return W,tokens,tuple(sources)
class Test(unittest.TestCase):
 def test_exact_capture_and_full_oracle(self):
  W,tokens,sources=make();h=handoff.data_sha256(W);a,r=capture(W,h,tokens,sources,column_chunk=7);self.assertEqual(handoff.data_sha256(W),h);self.assertTrue(r['full_CE_bytes_receipts_exact']);self.assertFalse(r['authority']or r['execution_permitted']);self.assertTrue(r['source_authority_verified_by_caller_only'])
  X=np.stack([np.frombuffer(s.onset.feature_bytes,np.float32).astype(np.float64)for s in sources]);ref=X@W.double().numpy();np.testing.assert_allclose(a.baseline,ref,rtol=0,atol=1e-12);b,r=capture(W,h,tokens,sources,column_chunk=9,known_reference=ref[:,a.known_cols]);x=choose(a,quota=2,top_k=4);y=choose(a,quota=2,method='dense');self.assertEqual(x['chosen'],y['chosen']);self.assertEqual(x['receipts'],y['receipts'])
 def test_missing_full_W_and_error_mismatch_refused(self):
  W,tokens,sources=make();h=handoff.data_sha256(W)
  for bad in (W[:,:10].contiguous(),W.double()):
   with self.assertRaises(ValueError):capture(bad,h,tokens,sources)
  z=sources[0].onset;bad_step=dataclasses.replace(z,error_bytes=z.error_bytes[:-1]+bytes([z.error_bytes[-1]^1]));bad=(dataclasses.replace(sources[0],onset=bad_step),)+sources[1:]
  with self.assertRaises(ValueError):capture(W,h,tokens,bad)
  with self.assertRaises(ValueError):capture(W,'0'*64,tokens,sources)
 def test_wrong_phase_source_and_bounds_refused(self):
  W,tokens,sources=make();h=handoff.data_sha256(W);z=sources[0].onset
  for bad_step in (dataclasses.replace(z,source='other'),dataclasses.replace(z,target_token_id=50256),dataclasses.replace(z,phase='STOP')):
   bad=(dataclasses.replace(sources[0],onset=bad_step),)+sources[1:]
   with self.assertRaises(ValueError):capture(W,h,tokens,bad)
  with self.assertRaises(ValueError):capture(W,h,tokens,sources,byte_cap=1)
if __name__=='__main__':unittest.main()
