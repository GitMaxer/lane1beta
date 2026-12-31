"""Single-clause anchor/calibration interface pure controls."""
import unittest
from hashlib import sha256
from dataclasses import replace
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation_interface import (
    ClauseEvidence,span_view,fit_pair,anchor_and_calibrate)

def digest(s):return sha256(s.encode()).hexdigest()

class ClauseOrientationContracts(unittest.TestCase):
    def setUp(self):
        basis=np.eye(64);self.a=basis[[0,10,1]];self.b=basis[[0,11,1]];self.spans=((0,1),(2,3))
        va=np.array(span_view(self.a,self.spans));vb=np.array(span_view(self.b,self.spans))
        sigs=((False,True,False,False,True,False),(False,False,True,True,False,False))
        fit=[]
        for g in range(8):
            for j,sig in enumerate(sigs):
                for i,x in enumerate((va,vb)):
                    for k,y in enumerate((va,vb)):
                        fit.append((f"fit{g}",j^int(i!=k),{"last":(sig,x,y)},digest(f"fit{g}:{j}:{i}:{k}")))
        self.pair=fit_pair(fit)
        self.anchor=[];self.cal=[]
        for i in range(8):
            tok=self.a if i%2==0 else self.b
            self.anchor.append(ClauseEvidence.from_tokens(f"a{i}",digest(f"a{i}"),tok,self.spans,i%2))
            self.cal.append(ClauseEvidence.from_tokens(f"c{i}",digest(f"c{i}"),tok,self.spans,i%2))
            self.cal.append(ClauseEvidence(f"u{i}",digest(f"u{i}"),None,None))
    def test_external_sign_anchor_and_unknown(self):
        model=anchor_and_calibrate(self.pair,self.anchor,self.cal)
        q=model.predict(self.a,self.spans);p=model.predict(self.b,self.spans)
        self.assertEqual((q["status"],q["agent_index"],p["agent_index"]),("candidate",0,1))
        self.assertEqual(q["authority"],"candidate_only")
        self.assertEqual(model.predict(self.a,((0,2),(2,3)))["status"],"unknown")
        flipped=[replace(r,agent_slot=1-r.agent_slot) for r in self.anchor]
        flipped_cal=[replace(r,agent_slot=1-r.agent_slot) if r.agent_slot is not None else r for r in self.cal]
        other=anchor_and_calibrate(self.pair,flipped,flipped_cal)
        self.assertEqual(other.predict(self.a,self.spans)["agent_index"],1)
    def test_inconsistent_anchor_and_overlap_refused(self):
        bad=list(self.anchor);bad[0]=replace(bad[0],agent_slot=1-bad[0].agent_slot)
        with self.assertRaises(ValueError):anchor_and_calibrate(self.pair,bad,self.cal)
        bad=list(self.cal);bad[0]=replace(bad[0],group=self.anchor[0].group)
        with self.assertRaises(ValueError):anchor_and_calibrate(self.pair,self.anchor,bad)
    def test_same_context_unknown_disables(self):
        bad=[replace(r,view=span_view(self.a,self.spans)) if r.agent_slot is None else r for r in self.cal]
        model=anchor_and_calibrate(self.pair,self.anchor,bad)
        self.assertIsNone(model.radius)
        self.assertEqual(model.predict(self.a,self.spans)["status"],"unknown")

if __name__=="__main__":unittest.main()
