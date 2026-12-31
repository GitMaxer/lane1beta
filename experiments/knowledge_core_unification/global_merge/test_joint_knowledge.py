import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import PATHS,target
from ..hkb.contract import LABELS,MAX_BYTES,MAX_READ_BYTES,encode,decode
from ..purple_vsa2_joint_trajectory_p101.test_joint_trajectory import alt,P,Q,MIX,AXES
from ..purple_vsa2_joint_trajectory_p101.joint_trajectory import JointTrajectory
from ..purple_vsa2_experience_joint_p106.experience_joint import ExperienceJointFrame
from ..purple_vsa2_experience_joint_p106.test_experience_joint import setup,acquire
from ..orange_morphogenesis.correlated_trajectory import read as orange_read

class JointKnowledgeTests(unittest.TestCase):
    def test_one_owner_exact_lazy_pair_matches_both_donors(self):
        for seed in (10237,10243):
            for width in (256,512):
                w,c,s,v,p,maps,cohort=setup(seed);acquire(c,s,cohort)
                catalog,body=c.views()
                from ..hkb.superposition import Memory
                memory=Memory.acquire(body,("sense",),width=width,seed=seed)
                for path in PATHS:
                    q=w.queries["held-0"];cor=alt(q,[(P,P),(Q,Q)]);anti=alt(q,[(P,Q),(Q,P)])
                    a=c.read_alternatives(cor,v,p,path,width=width,seed=seed)
                    b=c.read_alternatives(anti,v,p,path,width=width,seed=seed)
                    self.assertEqual((a.status,b.status),("inferred_alternatives",)*2)
                    dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(P,P))),path,maps))
                    x,y=dest
                    self.assertAlmostEqual(float(np.abs(np.asarray(a.pair(x,y))-b.pair(x,y)).sum()),2.,places=9)
                    for packet,result in ((cor,a),(anti,b)):
                        o=orange_read(memory,p,packet,catalog,v,path)
                        np.testing.assert_allclose(result.pair(x,y),o.pair(x,y),atol=1e-10,rtol=0.)
                        self.assertFalse(decode(result.wire(),MAX_READ_BYTES)["execution_permitted"])

    def test_soft_dependence_and_failed_branch(self):
        w,c,s,v,p,maps,cohort=setup(10247);acquire(c,s,cohort)
        path=PATHS[0];q=w.queries["held-0"]
        doc=decode(alt(q,[(MIX,MIX)]))
        dest=tuple(LABELS[i] for i in target(dict(zip(AXES,(MIX,MIX))),path,maps))
        x,y=dest
        a=c.read_alternatives(encode(doc),v,p,path)
        self.assertEqual(a.status,"inferred_alternatives");self.assertIsNone(a.pair(x,y))
        doc["alternatives"][0]["dependence"]="independent"
        b=c.read_alternatives(encode(doc),v,p,path)
        self.assertIsNotNone(b.pair(x,y))
        doc=decode(alt(q,[(P,P),(Q,Q)]))
        doc["alternatives"][1]["levels"][LABELS[AXES[0]]]+=1
        bad=c.read_alternatives(encode(doc),v,p,path)
        self.assertEqual(bad.status,"alternative_refused");self.assertIsNone(bad.pair(x,y))
        self.assertFalse(bad.marginal)
    def test_generated_output_limit_not_expanded_input(self):
        raw=encode({"read":"x"*(MAX_BYTES+1)})
        with self.assertRaises(ValueError):decode(raw)
        f=JointTrajectory("p","a","m","t",("a",),"unknown",raw)
        self.assertFalse(decode(ExperienceJointFrame("g",f).wire(),MAX_READ_BYTES)["execution_permitted"])
        with self.assertRaises(ValueError):replace(f,navigation=encode({"read":"x"*MAX_READ_BYTES})).wire()
