"""Mechanical contracts for actual-role path candidates, not native evidence."""
import unittest
from dataclasses import replace
import numpy as np
import torch
from .wave23_actual_path_geometry import sha
from .wave23_walsh_path import fwht,parameters,carrier
from .wave23_walsh_batch import fwht_batch,compile_bank,direct,cached
from .wave23_walsh_transaction import project_sequences
from .wave23_ordered_path import scoped
from .test_wave23_contracts import Fixture,Code
from ..blue_wave17_hypergraph.native_candidate import hasharray

class Tests(unittest.TestCase):
    def test_exact_walsh_orthogonality_and_reversal(self):
        basis=np.eye(64);H=fwht_batch(basis)
        self.assertLess(float(np.max(abs(H@H.T-basis))),1e-14)
        A=np.random.default_rng(42).normal(size=(2,64));P=parameters(11933)
        self.assertLess(float(np.max(abs(fwht(A[0])-fwht_batch(A)[0]))),1e-15)
        x=carrier(*A,'walsh_wedge1',P,.22);y=carrier(*A[::-1],'walsh_wedge1',P,.22)
        self.assertGreater(float(np.linalg.norm(x-y)),.4)
        self.assertLess(float(np.max(abs(x+y-2*np.cos(.22)*(A[0]/np.linalg.norm(A[0])+A[1]/np.linalg.norm(A[1]))/np.linalg.norm(A[0]/np.linalg.norm(A[0])+A[1]/np.linalg.norm(A[1]))))),1e-12)
    def test_atomic_transaction_and_stale_refusal(self):
        x=np.random.default_rng(43).normal(size=(4,64));seed=11983;P=parameters(seed);sp='a'*64;op='b'*64
        rows=tuple((i,sha(v),tuple(v))for i,v in enumerate(x));B=compile_bank(rows,source_pin=sp,physical_owner=op,seed=seed)
        pairs=((0,1),(1,0),(2,3));d=direct(x[[0,1,2]],x[[1,0,3]],P[3][0])
        t=project_sequences(B,(pairs,pairs),source_pin=sp,physical_owner=op)
        self.assertLess(float(np.max(abs(t[0]-d))),1e-12)
        self.assertTrue(np.array_equal(t[0],t[1]))
        self.assertRaises(ValueError,project_sequences,B,(pairs,),source_pin='f'*64,physical_owner=op)
        self.assertRaises(ValueError,project_sequences,replace(B,rows=B.rows[::-1]),(pairs,),source_pin=sp,physical_owner=op)
    def test_path_only_decoder_change(self):
        core=Fixture();A,B=core.A,core.B;bank={'a':(A,0,hasharray(A.numpy()),1.),'b':(B,1,hasharray(B.numpy()),1.)};receipts=[]
        for mode in ('weighted','wedge','walsh_wedge1','symmetric_sham'):
            core.events=[];r=[]
            with scoped(core,Code(),bank,mode,r):q,l5=core.gen('a; b')
            self.assertAlmostEqual(r[0]['path_angle'],.22,places=5)
            self.assertEqual(r[0]['mesh_query_sha'],r[0]['path_sha'])
            receipts.append(r[0])
        self.assertEqual(len({tuple(z['step_inputs'])for z in receipts}),1)
        self.assertEqual(len({z['l5_sha']for z in receipts}),1)
        self.assertEqual(len({z['son_sha']for z in receipts}),1)
        self.assertEqual(len({z['path_common_sha']for z in receipts}),1)
        # A single e0/e1 orientation can make the upper-triangle dense
        # wedge and symmetric control identical. Only reversal is the
        # discriminating contract; don't require accidental separation.
        for mode in ('wedge','walsh_wedge1','symmetric_sham'):
            h=[]
            for prompt in ('a; b','b; a'):
                r=[]
                with scoped(core,Code(),bank,mode,r):core.gen(prompt)
                h.append(r[0]['path_sha'])
            if mode=='symmetric_sham':self.assertEqual(h[0],h[1])
            else:self.assertNotEqual(h[0],h[1])

if __name__=='__main__':unittest.main()
