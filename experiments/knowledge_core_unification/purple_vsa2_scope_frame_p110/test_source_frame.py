import unittest
import numpy as np
from ..purple_vsa2_scope_role_p108.run import Names,features
from ..purple_vsa2_scope_memory_p109.scope_memory import Memory,Theta,Witness
from .source_frame import RoleProgram,read

class SourceFrameTests(unittest.TestCase):
    def test_scope_edit_does_not_change_role_or_grant_fact(self):
        names=Names((((1,),"a"),((2,),"b")))
        tokens=(1,3,2,6,7,9)
        spans=names.read(tokens)
        v=features(tokens,spans,64,7,"hv")
        x=np.stack([v,-v,np.roll(v,1)])
        role=RoleProgram.fit(x,np.array([0,1,2]),64,7,"hv",
                             dict(alpha=.1,confidence=0.,margin=0.,novelty=-1.))
        theta=Theta(256,123,("fiction","reported"))
        old=Memory(theta)
        w1=Witness("s1","g1",(10,20,9),(10,20,6,7,9),"fiction")
        w2=Witness("s2","g2",(11,21,9),(11,21,6,7,9),"fiction")
        new=old.acquire(w1).acquire(w2)
        a,b=read(tokens,role,names,old),read(tokens,role,names,new)
        self.assertEqual(a.role,b.role)
        self.assertEqual(a.role_scores,b.role_scores)
        self.assertEqual(a.role_theta,b.role_theta)
        self.assertEqual(a.scope_theta,b.scope_theta)
        self.assertNotEqual(a.scope_M,b.scope_M)
        self.assertEqual(a.scope_status,"unknown")
        self.assertEqual(b.scope_candidate,"fiction")
        self.assertFalse(a.fact_authority or b.fact_authority or b.execution_permitted)

if __name__=="__main__":unittest.main()
