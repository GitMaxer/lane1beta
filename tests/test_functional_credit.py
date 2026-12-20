import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from ziwago.scco import AdaptiveConfig,AdaptiveMesh
from ziwago.scco.adaptive_runtime import Engram
from ziwago.scco.core import Config,Edge
from ziwago.scco.functional_credit import PredictionLedger,choose,cold_consolidate
from ziwago.scco.memory_checkpoint import save_memory,load_memory,configuration
from test_scco_integration import differences
from run_credit_08 import replay

def scout(hierarchy=False):
    m=AdaptiveMesh(Config(zones=2,sources_per_zone=4,populations=8,refractory_ticks=0),[Edge(i,i,3.) for i in range(4)],adaptive=AdaptiveConfig(level1=3,level2=1,sem_release_power=.25,hierarchy=hierarchy),stream_ids=('org',),start_tick=1)
    for i,k in enumerate([(0,2),(1,2),(3,2)]):m.banks[0]['contacts'][0][k]=Engram(4+i,k)
    return m

class CreditTests(unittest.TestCase):
    def test_receipt_is_copied_and_target_arrives_later(self):
        l=PredictionLedger(4,2);x=np.ones((2,4),dtype=np.uint8);l.commit(0,5,x);x.fill(0)
        self.assertEqual(len(l.receipts),0)
        with self.assertRaises(ValueError):l.resolve(0,5,1)
        self.assertEqual(l.resolve(0,6,1).frames.sum(),8)
        with self.assertRaises(ValueError):l.resolve(0,7,1)
        with self.assertRaises(ValueError):l.commit(0,7,x)
    def test_receipt_pending_and_invalid_outcome(self):
        l=PredictionLedger(2,2,capacity=1);x=np.zeros((1,2),dtype=np.uint8);l.commit(1,2,x)
        with self.assertRaises(ValueError):l.commit(2,3,x)
        with self.assertRaises(ValueError):l.resolve(2,3,1)
        with self.assertRaises(ValueError):l.resolve(1,3,2)
        l.resolve(1,3,0);l.commit(2,4,x);l.resolve(2,5,1);self.assertEqual([r.ident for r in l.receipts],[2])
    def test_reject_invalid_prefix(self):
        l=PredictionLedger(2,2)
        for x in (np.ones((2,3)),np.full((2,2),.5),np.zeros((257,2)),np.zeros((0,2))):
            with self.assertRaises(ValueError):l.commit(0,0,x)
    def test_credit_not_frequency(self):
        torch.set_num_threads(1);l=PredictionLedger(4,2)
        for i in range(48):
            y=i%2;l.commit(i,2*i,np.array([[1,1,1,y]],dtype=np.uint8));l.resolve(i,2*i+1,y)
        r=list(l.receipts);result=choose(r[:24],r[24:],2,[2,3],1,2)
        self.assertEqual(result['selected'],[3]);self.assertLess(result['validation_loss'],.3)
        with self.assertRaises(ValueError):choose(r[24:],r[:24],2,[2,3],1,2)
    def test_no_forced_consolidation(self):
        l=PredictionLedger(4,2)
        for i in range(48):l.commit(i,2*i,np.ones((1,4),dtype=np.uint8));l.resolve(i,2*i+1,i%2)
        r=list(l.receipts);self.assertEqual(choose(r[:24],r[24:],2,[2,3],2,2)['selected'],[])
    def test_cold_graph_preserves_scout_and_zone(self):
        m=scout();before=m.snapshot();n,mapping=cold_consolidate(m,[5]);self.assertEqual(mapping,{5:4});self.assertEqual(n._streams[0].population_zones[4],m._streams[0].population_zones[5]);self.assertFalse(n.adaptive.grow);self.assertEqual(differences(m.snapshot(),before),[])
        for ids in ([5,5],[0],[7]):
            with self.assertRaises(ValueError):cold_consolidate(m,ids)
        with self.assertRaises(ValueError):cold_consolidate(scout(True),[5])
    def test_exact_physical_projection(self):
        m=scout();full,_=cold_consolidate(m,[4,5,6]);n,mapping=cold_consolidate(m,[6,5]);x=np.zeros((80,2,4),dtype=np.uint8)
        for t in range(0,75,8):x[t,0,1]=x[t,0,3]=x[t+2,0,2]=1
        c=np.broadcast_to(np.array([[.9,.05,0],[.8,.22,0]]),(len(x),2,3));ticks=np.arange(1,len(x)+1)
        a,b=replay(full,x,c,ticks),replay(n,x,c,ticks)
        self.assertTrue(np.array_equal(a[:,:4],b[:,:4]));self.assertGreater(int(b[:,4:6].sum()),0)
        for old,new in mapping.items():self.assertTrue(np.array_equal(a[:,old],b[:,new]))
        self.assertEqual(int(b[:,6:].sum()),0)
    def test_cold_checkpoint(self):
        m,_=cold_consolidate(scout(),[5]);c=m._streams[0]
        fresh=AdaptiveMesh(m.cfg,c.edges,adaptive=m.adaptive,stream_ids=m.stream_ids,population_zones=c.population_zones,start_tick=1)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'memory.json';save_memory(m,p);load_memory(fresh,p);self.assertEqual(fresh.graph_digest(),m.graph_digest())

if __name__=='__main__':unittest.main()
