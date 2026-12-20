import unittest
import numpy as np
from ziwago.scco.action_genesis import ActionGenesis,ActionOutcome,Trace,DoorWorld,ValueHead,select

class TestActionGenesis(unittest.TestCase):
    def test_interaction_not_marginal(self):
        z=[];a=[];y=[]
        for i in range(80):
            s=1 if (i//2)%2 else -1;k=(i//4)%2;z.append([s,(-1)**i]);a.append(k);y.append(int(k==(s==1)))
        p,d=select(np.array(z),np.array(a),np.array(y),[(0,1),(2,3)],35,permutations=199)
        self.assertEqual(p['strict'],(0,));self.assertEqual(p['association'],())
    def test_null_constant(self):
        z=np.tile([[-1],[1],[1],[-1]],(20,1));a=np.tile([0,1,0,1,1,0,1,0],10);p,_=select(z,a,np.ones(80,int),[(0,1)],5);self.assertEqual(p['strict'],())
    def test_receipt_chronology(self):
        b=ActionGenesis([(0,1)]);z=np.array([1]);b.commit(0,1,0,z);z[0]=-1
        self.assertEqual(b.pending[3][0],1)
        for r in (ActionOutcome(0,1,0,1),ActionOutcome(0,2,1,1),dict(episode=0,tick=2,action=0,reward=1)):
            with self.assertRaises(ValueError):b.resolve(r)
        b.resolve(ActionOutcome(0,2,0,1));self.assertEqual(len(b.rows),1)
        with self.assertRaises(ValueError):b.resolve(ActionOutcome(0,3,0,1))
    def test_world_action_once(self):
        a=DoorWorld([0],[.5]);b=DoorWorld([0],[.5]);self.assertEqual(a.act(0,0,2).reward,1);self.assertEqual(b.act(0,1,2).reward,0)
        with self.assertRaises(ValueError):a.act(0,1,3)
    def test_trace_and_head(self):
        t=Trace(2,horizon=96);t.step(0,[1,0],[1,1]);t.step(1,[0,1],[1,1]);self.assertEqual(t.order([(0,1)])[0],1);copy=t.copy();copy.step(2,[1,0],[1,1]);self.assertEqual(copy.order([(0,1)])[0],-1);self.assertEqual(t.order([(0,1)])[0],1)
        x=np.tile([[-1],[1],[1],[-1]],(20,1));a=np.tile([0,0,1,1],20);y=(a==(x[:,0]>0)).astype(int);h=ValueHead(x,a,y);np.testing.assert_array_equal(h.action([[-1],[1]]),[0,1])
    def test_budget(self):
        with self.assertRaises(ValueError):ActionGenesis([(i,i+1) for i in range(513)])
        b=ActionGenesis([(0,1)],capacity=4)
        for i in range(4):b.commit(i,2*i,0,[1]);b.resolve(ActionOutcome(i,2*i+1,0,1))
        with self.assertRaises(ValueError):b.commit(4,8,1,[1])
    def test_unsigned_actions_same_prediction(self):
        x=np.tile([[-1],[1],[1],[-1]],(10,1));a=np.tile([0,0,1,1],10);y=(a==(x[:,0]>0)).astype(int);h=ValueHead(x,a,y);np.testing.assert_array_equal(h.predict(x,a),h.predict(x,a.astype(np.uint8)))
