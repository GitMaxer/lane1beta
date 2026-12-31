"""Pure contracts for source-group paired role orientation, no native claim."""
import unittest
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import feature,evaluate

class RoleOrientationContracts(unittest.TestCase):
    def panels(self):
        same=(False,True,False,False,True,False)
        swap=(False,False,True,True,False,False)
        self_pair=(True,False,False,False,False,True)
        unknown=(False,False,False,False,False,False)
        vec=np.eye(24)[0]
        data={s:[] for s in ("fit","cal","test","paraphrase")}
        for section in data:
            start={"fit":0,"cal":8,"test":16,"paraphrase":24}[section]
            for g in range(start,start+8):
                for i,(sig,j) in enumerate(((same,0),(swap,1),(self_pair,2),(unknown,-1))):
                    for a in (1,-1):
                        for b in (1,-1):
                            y=-1 if j<0 else 2 if j==2 else j^int(a!=b)
                            h=sha256(f"{section}:{g}:{i}:{a}:{b}".encode()).hexdigest()
                            data[section].append((g,y,{"last":(sig,a*vec,b*vec)},h))
        return data
    def test_pair_supervision_learns_context_orientation(self):
        q=evaluate(self.panels(),"last")
        self.assertTrue(q["held_gate"]);self.assertEqual(q["held"]["correct"],q["held"]["known"])
        self.assertEqual(q["held"]["accepted_unknown"],0)
        self.assertEqual(len(q["alignment"]),2)
    def test_source_overlap_and_replay_rejected(self):
        p=self.panels();g,y,feat,h=p["cal"][0];p["cal"][0]=(p["fit"][0][0],y,feat,h)
        with self.assertRaises(ValueError):evaluate(p,"last")
        p=self.panels();g,y,feat,h=p["cal"][0];p["cal"][0]=(g,y,feat,p["fit"][0][3])
        with self.assertRaises(ValueError):evaluate(p,"last")
    def test_mask_and_order_controls(self):
        e=np.eye(64);v=e[[0,10,1,20,0,11,1]];mask=np.array([1,0,1,0,1,0,1],bool)
        q=feature(v,mask,"last");r=feature(v,mask,"last_recode")
        self.assertEqual(q[0],r[0]);self.assertAlmostEqual(np.linalg.norm(q[1]),np.linalg.norm(r[1]),places=12)
        changed=v.copy();changed[[4,6]]=changed[[6,4]]
        self.assertNotEqual(q[0],feature(changed,mask,"last")[0])
        self.assertIsNone(feature(v,~mask,"last"))
        with self.assertRaises(ValueError):feature(np.zeros_like(v),mask,"last")
    def test_no_context_conflict_refuses(self):
        p=self.panels()
        for section,rows in p.items():
            for i,(g,y,f,h) in enumerate(rows):
                sig,_,_=f["last"];rows[i]=(g,y,{"last":(sig,np.ones(1),np.ones(1))},h)
        r=evaluate(p,"last");self.assertFalse(r["held_gate"])
        self.assertEqual(r["held"]["correct"],0)
        self.assertEqual(r["held"]["wrong"],0)

if __name__=="__main__":unittest.main()
