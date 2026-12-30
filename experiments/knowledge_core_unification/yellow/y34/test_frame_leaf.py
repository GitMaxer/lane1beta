import unittest
from collections import defaultdict
import numpy as np
import torch
import frame_panel as fp
import frame_leaf as fl
import oct_leaf as old
import anchored_frame as af
import relation_writer as rw
class Tests(unittest.TestCase):
    def test_inventory(self):
        events=fp.queries();facts=fp.facts();truth=fp.teacher(events,facts)
        self.assertEqual(len(events),225);self.assertEqual(len(facts),220)
        by=defaultdict(set)
        for e in events:
            if e.split=="held_wrapper":by[e.key].add(truth[e.source_id]);self.assertNotIn(truth[e.source_id].encode(),e.raw)
            elif e.split=="negative":self.assertIsNone(truth[e.source_id])
        self.assertEqual(set(map(len,by.values())),{10})
        self.assertEqual(len(by),11)
        self.assertEqual(len({e.source_id for w in (1,4,7,10,13)for e in fp.schedule(events,w)}),110)
    def test_extension_versions(self):
        events=fp.queries();qr,registry,rec=rw.registries(events,fp.facts())
        try:
            for e in events:
                if e.split!="held_wrapper":continue
                a,b=rec[e.source_id];d=fl.derive(e,a,b)
                self.assertIsNotNone(d)
                if e.context.literal in fp.CONTEXTS[:8]:self.assertEqual(d,old.derive(e,a,b))
                else:self.assertIn("geometry:"+af.VERSION,d[0].scope)
        finally:registry.close()
    def test_chart_read_creation_guard_and_q8_exact(self):
        w=object.__new__(fl.FrameWriter);w.mode21="frame10";w.descriptors={};w.writer_active=False
        a=np.zeros(64,dtype=np.float32);a[:24]=np.arange(1,25);a/=np.linalg.norm(a.astype(np.float64));x=torch.from_numpy(a);key=("scope","giver","person","Mia");events=[]
        with self.assertRaises(RuntimeError):w.event_geometry(x,fp.CONTEXTS[8],key,False,events.append)
        w.writer_active=True
        for i,c in enumerate(fp.CONTEXTS[:8]):y,_=w.event_geometry(x,c,key,True,events.append);z,_=old.geometry(x,c,"q8",True);self.assertTrue(torch.equal(y,z))
        self.assertEqual(len(events),1);w.writer_active=False;pin=w.descriptor_digest()
        y,_=w.event_geometry(x,fp.CONTEXTS[8],key,False,events.append);self.assertEqual(w.descriptor_digest(),pin)
        v,_=w.event_geometry(x,fp.CONTEXTS[9],key,False,events.append);self.assertLess(abs(float(y.double()@v.double())),1e-6)
        b=x.clone();b[:24]+=.0001;b=b/b.norm()
        with self.assertRaises(RuntimeError):w.event_geometry(b,fp.CONTEXTS[8],key,False,events.append)
if __name__=="__main__":unittest.main()
