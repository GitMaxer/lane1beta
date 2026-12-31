import unittest,numpy as np
from .grounded_lifecycle import sample,issue_registry,build,read
class TestGroundedLifecycle(unittest.TestCase):
    def test_selective_child_revocation_and_global_dependency(self):
        def rows(parent,role,n,offset):
            out=[]
            for j in range(n):
                for a in range(2):
                    q=np.zeros(64);q[parent*2+a]=1;y=np.zeros(256);y[parent*2+a]=1
                    out.append(sample(f'{parent}:{role}:{j}:{a}',f'{role}:{offset+j}',tuple(map(float,q)),tuple(map(float,y)),role))
            return out
        f0=rows(0,'root_fit',8,0);f1=rows(1,'root_fit',8,0);cal=rows(0,'root_cal',4,0);c0=rows(0,'child_cal',4,0);c1=rows(1,'child_cal',4,0);r0=rows(0,'route_fit',4,0);r1=rows(1,'route_fit',4,0)
        reg=issue_registry('a'*64,f0+f1+cal+c0+c1+r0+r1);rp=reg.digest()
        o=build(reg,((0,f0,c0,r0),(1,f1,c1,r1)),f0+f1+cal,expected_registry=rp,seed=58);op=o.digest()
        a=read(o,reg,f0[0].cue,expected_owner=op,expected_registry=rp);b=read(o,reg,f1[0].cue,expected_owner=op,expected_registry=rp)
        self.assertEqual(a.status,'grounded_candidate');self.assertEqual(b.status,'grounded_candidate');self.assertFalse(a.execution_permitted)
        rev=o.revoke(c0[0].group,reg,expected_owner=op,expected_registry=rp)
        self.assertEqual(read(rev,reg,f0[0].cue,expected_owner=op,expected_registry=rp).status,'foreign_generation')
        aa=read(rev,reg,f0[0].cue,expected_owner=rev.digest(),expected_registry=rp);bb=read(rev,reg,f1[0].cue,expected_owner=rev.digest(),expected_registry=rp)
        self.assertEqual(aa.status,'coarse_candidate');self.assertEqual(bb,b);self.assertNotIn(c0[0].digest(),aa.source_pins)
        glob=rev.revoke(f1[0].group,reg,expected_owner=rev.digest(),expected_registry=rp)
        self.assertEqual(read(glob,reg,f0[0].cue,expected_owner=glob.digest(),expected_registry=rp).status,'uncertain')
        bad=sample(f0[0].group,f0[0].participant,f1[0].cue,f0[0].effect,'root_fit')
        with self.assertRaises(ValueError):build(reg,((0,[bad]+f0[1:],c0,r0),(1,f1,c1,r1)),f0+f1+cal,expected_registry=rp,seed=58)
