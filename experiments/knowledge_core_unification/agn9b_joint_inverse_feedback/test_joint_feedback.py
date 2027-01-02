import unittest
from unittest.mock import patch
import joint_feedback as jf
class Joint(unittest.TestCase):
 def test_select_only_qualified_beats_controls(self):
  v={'a':dict(calibrated=True,gain=.2),'b':dict(calibrated=False,gain=.3),'l':dict(calibrated=True,gain=.1),'s':dict(calibrated=True,gain=.15)}
  with patch.object(jf,'arm_gate',side_effect=lambda p,k:v[k]):
   best,rows=jf.select(None,{'a':('aware',.5,'l','s'),'b':('static',1.,'l','s')});self.assertEqual(best['arm'],'a');self.assertEqual([x['eligible'] for x in rows],[True,False])
   v['s']['gain']=.2;best,_=jf.select(None,{'a':('aware',.5,'l','s')});self.assertIsNone(best)
