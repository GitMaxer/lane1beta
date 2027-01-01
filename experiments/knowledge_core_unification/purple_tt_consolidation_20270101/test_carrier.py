import unittest
from dataclasses import replace
import numpy as np
from .carrier import Snapshot, equivalent
from .benchmark import fixture

class GuardTests(unittest.TestCase):
    def setUp(self):
        shape,self.records=fixture(260121)
        self.m=Snapshot.build(shape,self.records,rank_cap=4)
        self.key=next(iter(self.records))
        self.pin,self.val=self.records[self.key]
    def test_batch_same(self):
        req=list((k,p) for k,(p,v) in self.records.items())
        self.assertEqual(self.m.read_many(req,0),tuple(self.m.read(k,p,0) for k,p in req))
    def test_tamper(self):
        for changed in (replace(self.m,epoch=4), replace(self.m,error_bound=1.), replace(self.m,shape=(1,1,1,4))):
            self.assertFalse(changed.valid())
            self.assertEqual(changed.read(self.key,self.pin,changed.epoch)[0],"interference")
        core=self.m.cores[0].copy();core[0,0,0]+=1
        tampered=replace(self.m,cores=(core,*self.m.cores[1:]))
        self.assertFalse(tampered.valid())
        with self.assertRaises(ValueError):
            tampered.update(self.key,"next",self.val,old_pin=self.pin,current_epoch=0,next_epoch=1)
    def test_write_guard(self):
        for kwargs in (dict(old_pin="wrong",current_epoch=0,next_epoch=1),
                       dict(old_pin=self.pin,current_epoch=1,next_epoch=2),
                       dict(old_pin=self.pin,current_epoch=0,next_epoch=2)):
            with self.assertRaises(ValueError):
                self.m.update(self.key,"next",self.val,**kwargs)
    def test_consolidation_boundary(self):
        changed=(.25,.25,.5,20/63)
        after=self.m.update(self.key,"corrected",changed,old_pin=self.pin,current_epoch=0,next_epoch=1)
        new=dict(self.records);new[self.key]=("corrected",changed)
        with self.assertRaises(ValueError): after.consolidate(self.records,1)
        with self.assertRaises(ValueError): after.consolidate(new,0)
        self.assertIsNone(after.consolidate(new,1,rank_cap=1))
        rebuilt=after.consolidate(new,1,rank_cap=8)
        self.assertIsNotNone(rebuilt)
        self.assertEqual(rebuilt.overlay,())
        self.assertTrue(equivalent(rebuilt.read(self.key,"corrected",1)[1],changed))
    def test_entropy_and_budget(self):
        sh,rec=fixture(260121,True)
        self.assertIsNone(Snapshot.build(sh,rec,rank_cap=4))
        sh,rec=fixture(260121)
        self.assertIsNone(Snapshot.build(sh,rec,rank_cap=4,byte_cap=1))
    def test_numerical_recovery(self):
        self.assertTrue(all(status=="observed" and equivalent(v,truth) for (status,v),(_,truth) in
                        zip(self.m.read_many(((k,p) for k,(p,v) in self.records.items()),0),
                            self.records.values(),strict=True)))
if __name__=="__main__":unittest.main()
