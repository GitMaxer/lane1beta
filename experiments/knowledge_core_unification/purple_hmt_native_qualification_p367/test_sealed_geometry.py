import dataclasses,types,unittest
import numpy as np
from ziwago.core import harmonic_microzones as h
from ziwago.core import adaptive_harmonic_morphogenesis as a
from .sealed_geometry import Session,pin

class Phy:
 n_zones=8;tick=0;time_ms=0.
 def __init__(self):self.zone_atp=np.ones(8);self.zone_ado=np.zeros(8);self.f_mod=1.
 def bundle(self):return dict(tick=self.tick,time_ms=self.time_ms,ach=1.,ne=1.,da=1.,ht=.3,f_mod=self.f_mod,awake=True)
class Encoder:
 def __init__(self):
  rng=np.random.default_rng(42);self.rows={}
  # Three panels: fit and validation of periodic source aliases; protected
  # panel matches independent address overlap. This is constructed evidence.
  for panel in range(3):
   for i in range(16):
    z=[];near=[];far=[]
    for m in range(8):
     orbit=(int(rng.integers(0,256))+np.arange(4)*64)%256
     rival=(orbit+(16,32,48)[m%3])%256;excluded=set(orbit)|set(rival)
     s=next(int(t)for t in rng.permutation(256)if t not in excluded and (t+1)%256 not in excluded)
     v=[*orbit,s];u=[*orbit,(s+1)%256];w=[*rival,s]
     if panel==2:u=v.copy();w=list(rng.choice(256,5,replace=False))
     z.append(v);near.append(u);far.append(w)
    for j,row in enumerate((z,near,far)):self.rows[panel*48+i*3+j]=np.sort(np.array(row,dtype=np.uint8),axis=-1)
 def compile_harmonic_microzones(self,ids,dtype):
  b=np.stack([self.rows[i] for i in ids]);return h.NativeMicrozoneTable(tuple(ids),b,h.encode(b,dtype=dtype))
 def panels(self):return tuple(tuple(tuple(range(i,i+3)) for i in range(j*48,(j+1)*48,3))for j in range(3))
class Tests(unittest.TestCase):
 def setUp(self):
  self.e=Encoder();self.p=Phy();self.c=a.capture_native_chemistry(self.p,range(8),owner_id='owner');self.s=a.initial_resonance(a.HarmonicGeometry.fixed(),self.c);self.tx=Session(self.e,self.p,range(8),'owner',self.s);self.ids=self.e.panels()
 def test_valid_real_source_transaction_and_replay(self):
  t=self.tx.prepare(self.ids);self.assertEqual(len(t.selected),2);new,r=self.tx.commit(t);self.assertEqual(len(r.changes),2);self.assertEqual(self.tx.generation,1);self.assertEqual(pin(new),pin(self.tx.snapshot()))
  with self.assertRaisesRegex(ValueError,'stale'):self.tx.commit(t)
 def test_equal_forged_ticket_is_refused(self):
  t=self.tx.prepare(self.ids);f=dataclasses.replace(t);self.assertEqual(t,f)
  with self.assertRaisesRegex(ValueError,'foreign'):self.tx.commit(f)
  self.tx.abort(t);self.assertEqual(self.tx.generation,0)
 def test_cross_panel_identity_renaming_cannot_launder_source(self):
  b=list(self.ids);b[1]=(b[0][0],)+b[1][1:]
  with self.assertRaisesRegex(ValueError,'overlap'):self.tx.prepare(b)
 def test_same_clock_chemistry_change_rejected(self):
  t=self.tx.prepare(self.ids);self.p.f_mod=.9
  with self.assertRaisesRegex(ValueError,'chemistry'):self.tx.commit(t)
  self.assertEqual(self.tx.generation,0);self.assertEqual(pin(self.tx.snapshot()),pin(self.s))
 def test_mutated_encoder_address_rejected(self):
  t=self.tx.prepare(self.ids);row=self.e.rows[0];row[0,0]=next(i for i in range(256)if i not in row[0]);row[0].sort()
  with self.assertRaisesRegex(ValueError,'source evidence'):self.tx.commit(t)
  self.assertEqual(self.tx.generation,0)
 def test_changed_m_state_rejected(self):
  t=self.tx.prepare(self.ids);self.s.coordinates.setflags(write=True);self.s.coordinates[0,0]=.5
  with self.assertRaisesRegex(ValueError,'mutated'):self.tx.commit(t)
 def test_foreign_owner_ticket_cannot_cross(self):
  t=self.tx.prepare(self.ids);other=Session(self.e,self.p,range(8),'owner',self.s);v=other.prepare(self.ids)
  with self.assertRaisesRegex(ValueError,'foreign'):other.commit(t)
  other.abort(v);self.tx.abort(t)
 def test_failed_or_cancelled_ticket_never_publishes(self):
  t=self.tx.prepare(self.ids);self.tx.abort(t);self.assertEqual(self.tx.generation,0)
  with self.assertRaisesRegex(ValueError,'stale'):self.tx.commit(t)
if __name__=='__main__':unittest.main()
