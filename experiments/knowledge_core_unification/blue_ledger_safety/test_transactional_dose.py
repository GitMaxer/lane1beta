import math,unittest,random
from dose import DoseLedger
from content_dose import ContentLedger
from transactional_dose import SafeDoseLedger,SafeContentLedger
def reference(v=.02):
 r=[]
 for i in range(96):
  r.extend([dict(lesson_id=str(i),position=0,target=i%2,role='ONSET',applied_native_norm=v,content=i%2),dict(lesson_id=str(i),position=1,target=50256,role='STOP',applied_native_norm=.01,content=i%2)])
 return r
def state(d):return d.i,dict(d.control),dict(d.actual)
class Tests(unittest.TestCase):
 def test_bad_values_atomic_and_retry(self):
  for C,args in [(SafeDoseLedger,()),(SafeContentLedger,(True,)),(SafeContentLedger,(False,))]:
   for invalid in (.9,float('nan'),float('inf'),-.1,True,'0.01'):
    with self.subTest(C=C.__name__,args=args,invalid=invalid):
     r=reference();d=C(r,*args);before=state(d);cap=d.offer(r[0]);self.assertEqual(state(d),before)
     with self.assertRaises(RuntimeError):d.settle(r[0],invalid)
     self.assertEqual(state(d),before);self.assertEqual(d.offer(r[0]),cap)
     fresh=C(r,*args);self.assertEqual(d.settle(r[0],.01),fresh.settle(r[0],.01));self.assertEqual(state(d),state(fresh))
 def test_wrong_slot_atomic(self):
  r=reference()
  for C,args in [(SafeDoseLedger,()),(SafeContentLedger,(True,))]:
   d=C(r,*args);before=state(d)
   for cb in (lambda:d.offer(r[1]),lambda:d.settle(r[1],0.)):
    with self.assertRaises(RuntimeError):cb()
    self.assertEqual(state(d),before)
 def test_reference_overflow_atomic(self):
  r=reference(1e308)
  for C,args in [(SafeDoseLedger,()),(SafeContentLedger,(True,))]:
   d=C(r,*args);d.settle(r[0],0.);d.settle(r[1],0.);before=state(d)
   with self.assertRaises(RuntimeError):d.settle(r[2],0.)
   self.assertEqual(state(d),before)
 def test_ordinary_exact(self):
  r=reference();rng=random.Random(44)
  for old,new,args in [(DoseLedger,SafeDoseLedger,()),(ContentLedger,SafeContentLedger,(True,)),(ContentLedger,SafeContentLedger,(False,))]:
   a,b=old(r,*args),new(r,*args)
   for slot in r:
    cap=a.offer(slot);self.assertEqual(cap,b.offer(slot));v=cap*rng.random()
    self.assertEqual(a.settle(slot,v),b.settle(slot,v));self.assertEqual(state(a),state(b))
   self.assertEqual(a.summary(),b.summary())
if __name__=='__main__':unittest.main(verbosity=2)
