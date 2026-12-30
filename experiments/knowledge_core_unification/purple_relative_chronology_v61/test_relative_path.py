import dataclasses,unittest
from relative_path import ARMS,FAMILIES,Frame,arm_plan,descriptors,sha
A,B,V,U,M,Z,S=[sha(x.encode())for x in ['A','B','qA','qB','motorA','zero','raw source']]
def record(path,boundary=10):
    xs=[]
    for i,role in enumerate(path,1):
        xs.append(Frame(boundary+i,'zero_control',None,Z,None)if role=='0'else Frame(boundary+i,'source',A if role=='A'else B,V if role=='A'else U,role))
    return tuple(xs+[Frame(boundary+len(xs)+1,'motor',A,M,'A')])
def desc(path,boundary=10,**kwargs):return descriptors(record(path,boundary),boundary,source_sha=S,authority=True,**kwargs)
class RelativePath(unittest.TestCase):
    def test_predeclared_arms(self):
        for arm in ARMS:
            o,i,x=arm_plan(arm);self.assertEqual(o[:i]+x+o[i:],arm)
            self.assertEqual(len(record(arm)),4)
    def test_translation_invariance(self):
        x,y=desc('A0B',0),desc('A0B',919)
        self.assertNotEqual(x['absolute_sha'],y['absolute_sha'])
        for k in ('relative_clock_sha','relative_event_sha','relative_lag_sha','bag_sha','source_receipt_sha'):self.assertEqual(x[k],y[k])
    def test_zero_slot_separates_timing_from_event_order(self):
        z=[desc(p)for p in ('0AB','A0B','AB0')]
        self.assertEqual(len({x['relative_event_sha']for x in z}),1)
        self.assertEqual(len({x['bag_sha']for x in z}),1)
        self.assertEqual(len({x['relative_clock_sha']for x in z}),3)
        self.assertEqual(len({x['relative_lag_sha']for x in z}),2)  # gap, not location before/after
    def test_repetition_is_occurrence_not_alias(self):
        z=[desc(p)for p in ('AAB','ABA','BAA')]
        self.assertEqual(len({x['bag_sha']for x in z}),1)
        self.assertEqual(len({x['relative_event_sha']for x in z}),3)
        self.assertTrue(all(x['event_count']==3 for x in z))
        self.assertNotEqual(desc('AB')['relative_event_sha'],z[0]['relative_event_sha'])
    def test_order_swap_same_bag(self):
        x,y=desc('A0B'),desc('B0A')
        self.assertEqual(x['bag_sha'],y['bag_sha'])
        self.assertNotEqual(x['relative_event_sha'],y['relative_event_sha'])
    def test_boundary_missing_or_duplicate_refusal(self):
        z=record('AAB')
        for bad,b in [(z,9),((z[0],z[0],*z[2:]),10),((z[1],z[0],*z[2:]),10)]:
            with self.assertRaises(RuntimeError):descriptors(bad,b,source_sha=S,authority=True)
        with self.assertRaises(RuntimeError):descriptors(z,10,source_sha=S,authority=False)
    def test_invalid_motor_and_fake_zero_identity(self):
        z=record('A0B')
        with self.assertRaises(RuntimeError):descriptors((*z[:-1],dataclasses.replace(z[-1],identity=Z)),10,source_sha=S,authority=True)
        with self.assertRaises(RuntimeError):descriptors((z[0],dataclasses.replace(z[1],identity=A),*z[2:]),10,source_sha=S,authority=True)
    def test_changed_source_vector_refuses(self):
        z=record('AAB')
        with self.assertRaises(RuntimeError):descriptors((z[0],dataclasses.replace(z[1],input_sha=U),*z[2:]),10,source_sha=S,authority=True)
if __name__=='__main__':unittest.main()
