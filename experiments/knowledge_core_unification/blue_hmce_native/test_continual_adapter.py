import unittest
from unittest.mock import patch
import math,numpy as np
import continual_adapter as c
import native_adapter as pre
import source_panel as s
from test_post_cleanup_adapter import Owner
class SpecificSham(unittest.TestCase):
    def test_candidate_exact_matched_sham(self):
        atlas,_=pre.make_atlas('A',seed=3481);x=s.sources('A')[0];origin=pre.direction
        for mode,variant in c.MODE_CANDIDATES.items():
            core=Owner();log=[];source_direction,_=pre.direction(atlas,x,variant)
            expected,_=pre.transport(core.raw.numpy(),source_direction,'sham')
            candidate,_=pre.transport(core.raw.numpy(),source_direction,variant)
            with patch.object(pre,'bpe_witness',return_value=([10],[])):
                with c.NativeScope(core,atlas,mode,[x],log.append).scope()as sense:
                    core._prepare_language_query(x.prompt,core.raw)
                    self.assertEqual(sense.calls,1)
            q=[r for r in log if r['stage']=='hmce_cleanup'][0];g=log[0]['geometry']
            self.assertEqual(q['actual'],pre.array_receipt(expected));self.assertEqual(g['source_candidate'],variant);self.assertEqual(g['joint_direction'],pre.array_receipt(source_direction));self.assertTrue(all(r['mode']==mode for r in log))
            self.assertIs(pre.direction,origin)
            n=core.raw.numpy().astype(np.float64);n/=np.linalg.norm(n);a=candidate.astype(np.float64);a/=np.linalg.norm(a);b=expected.astype(np.float64);b/=np.linalg.norm(b)
            aa=a-math.cos(.35)*n;bb=b-math.cos(.35)*n
            self.assertLess(abs(float((aa/np.linalg.norm(aa))@(bb/np.linalg.norm(bb)))),2e-6)
            self.assertLess(abs(q['control']['actual_angle']-.35),2e-6)
if __name__=='__main__':unittest.main(verbosity=2)
