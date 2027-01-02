import unittest,dataclasses
from types import SimpleNamespace
import numpy as np
import torch
from physical_window import Bits,bits,PhysicalFrame,physical_frame,Delivery,PrefixReceipt,relative_inventory,ordered_remaining,balanced_inventory,local_method
from ziwago.memory.native_knowledge_port import Lane

class Contract(unittest.TestCase):
    def frame(self,tick,tag=True):
        return SimpleNamespace(tick_id=tick,active_zone_ids=(0,),spikes_by_zone=torch.ones(1,1,4),
            mesh_activity=torch.arange(4,dtype=torch.float32).reshape(1,-1),
            mesh_final_source=torch.zeros(1,4,dtype=torch.int64) if tag else None,
            mesh_winner_zones=torch.zeros(1,4,dtype=torch.int64),zone_weights=torch.ones(1),
            zone_afferents=torch.ones(1,1,64),chemistry=SimpleNamespace(tick_id=tick,zone_state=torch.ones(1,3)))
    def delivery(self,*,tick=1,zone=0,source='src',applied=.5):
        h=bits(torch.ones(1,64))
        return Delivery(tick,zone,'record','object',0,source,h,.5,applied,1.,h,h,h,1.,.05,.05,.9)
    def prefix(self,frames=None,deliveries=None):
        return PrefixReceipt(1,0,0,2,'src','bank',0,'ca3',(),tuple(frames or [physical_frame(self.frame(1)),physical_frame(self.frame(2,False))]),
                             tuple(deliveries or [self.delivery()]))
    def test_mutable_receipt_refused(self):
        with self.assertRaises(ValueError):Bits('float32',(1,),bytearray(4))
        r=self.prefix()
        with self.assertRaises(ValueError):dataclasses.replace(r,frames=list(r.frames))
        with self.assertRaises(ValueError):dataclasses.replace(r,deliveries=list(r.deliveries))
    def test_exact_dtype_and_amp(self):
        a=torch.tensor([-1.0,2.1],dtype=torch.float32)
        v=bits(a);a.zero_();self.assertEqual(np.frombuffer(v.data,dtype=np.float32).tolist(),[-1.,float(np.float32(2.1))])
        self.assertNotEqual(v.sha,bits(a).sha)
    def test_missing_tag_is_explicit_tick(self):
        r=self.prefix();self.assertEqual(tuple(f.tick for f in r.frames),(1,2));self.assertTrue(r.frames[1].missing_mesh_tag)
    def test_noncontinuous_fails(self):
        with self.assertRaises(ValueError):self.prefix([physical_frame(self.frame(1)),physical_frame(self.frame(3))])
    def test_wrong_local_source_fails(self):
        with self.assertRaises(ValueError):self.prefix(deliveries=[self.delivery(source='foreign')])
    def test_wrong_active_zone_fails(self):
        with self.assertRaises(ValueError):self.prefix(deliveries=[self.delivery(zone=1)])
    def test_duplicate_delivery_fails(self):
        with self.assertRaises(ValueError):self.prefix(deliveries=[self.delivery(),self.delivery()])
    def test_no_amp_gain_above_cap(self):
        with self.assertRaises(ValueError):self.delivery(applied=.6)
    def test_relative_magnitude_retained(self):
        def lane(k,v):return Lane('page','relation',k,np.ones(64,dtype=np.float32)*v,.8)
        inv={0:(lane(0,1),lane(1,.25),lane(2,.5))}
        a=relative_inventory(inv,'relative')[0];b=relative_inventory(inv,'permuted_amplitude')[0]
        self.assertEqual(tuple(x.weight for x in a),(.8,.2,.4))
        self.assertEqual(sorted(x.weight for x in a),sorted(x.weight for x in b))
        self.assertEqual([x.index for x in a],[0,1,2]);self.assertEqual([x.index for x in relative_inventory(inv,'reverse_order')[0]],[2,1,0])
        self.assertEqual([x.weight for x in inv[0]],[.8]*3)
        self.assertEqual([x.values.tobytes() for x in inv[0]],[x.values.tobytes() for x in a])
    def test_unread_stable_priority(self):
        lanes=tuple(Lane('record','object',i,np.ones(64,dtype=np.float32)*(i+1),.5) for i in range(4))
        d=dataclasses.replace(self.delivery(),tile=2,geometry=bits(lanes[2].values))
        d2=dataclasses.replace(self.delivery(tick=2),tile=3,geometry=bits(lanes[3].values))
        p=self.prefix(deliveries=[d,d2])
        out=ordered_remaining({0:lanes},p,'unread_first')[0]
        self.assertEqual([out[i].index for i in (2,3,0,1)],[0,1,2,3])
        self.assertEqual([x.index for x in ordered_remaining({0:lanes},p,'repeat_prefix')[0]],[2,3,0,1])
        self.assertEqual({id(l) for l in out},{id(l) for l in lanes})
    def test_balanced_upcoming_slots_preserve_budget(self):
        lanes=tuple(Lane('record','object',i,np.ones(64,dtype=np.float32)*(i+1),.2+.1*i) for i in range(3))
        p=self.prefix()
        a=balanced_inventory({0:lanes},p,8,'balanced_relative')[0]
        b=balanced_inventory({0:lanes},p,8,'balanced_permuted')[0]
        # Six slots wrap twice; compare the exact prospective physical sum.
        indices=[i%3 for i in range(2,8)]
        self.assertAlmostEqual(sum(a[i].weight for i in indices),sum(b[i].weight for i in indices),places=12)
        self.assertNotEqual([x.weight for x in a],[x.weight for x in b])
        self.assertTrue(all(x.weight<=l.weight and y.weight<=l.weight for x,y,l in zip(a,b,lanes)))
        self.assertEqual([x.values.tobytes() for x in a],[l.values.tobytes() for l in lanes])
    def test_noop_restore_on_failure(self):
        a=SimpleNamespace(foo='old')
        with self.assertRaises(RuntimeError):
            with local_method(a,'foo','new'):raise RuntimeError('test')
        self.assertEqual(a.foo,'old')
    def test_frame_chemistry_clock(self):
        f=self.frame(1);f.chemistry.tick_id=2
        with self.assertRaises(ValueError):physical_frame(f)
if __name__=='__main__':unittest.main()
