import unittest
import numpy as np
from trajectory import Episode,digest
from phase_atlas import PhaseAtlas,audit

def episode(i,t,role,path,group,delta):
    states=np.vstack([np.asarray(delta)*k for k in range(5)]);return Episode('tiny',digest(['doc',i]),digest(['source',i]),group,role,path,t,(1,2,3,4,5),states)
class Test(unittest.TestCase):
    def fixtures(self):
        a=('a','b','c');b=('b','a','c');group=('one','two');other=('four','three')
        return tuple(episode(t*4+i,t,'giver',p,g,d)for t in range(3)for i,(p,g,d)in enumerate(((a,group,[1.,0.]),(b,group,[0.,1.]),(a,other,[1.,0.]),(b,other,[0.,1.]))))
    def test_training_source_path_changes_closed_prediction(self):
        es=self.fixtures();b=PhaseAtlas(es[:4]);a=b.predict(es[8],'ordered')[1];c=b.predict(es[9],'ordered')[1];self.assertFalse(np.array_equal(a,c))
    def test_no_intermediate_held_state_leak(self):
        es=self.fixtures();b=PhaseAtlas(es[:4]);e=es[8];changed=Episode(e.cohort,e.document,e.source_pin,e.group,e.role,e.path,e.template,e.ticks,np.vstack([e.state[0],np.ones((4,2))*20]));np.testing.assert_array_equal(b.predict(e,'ordered')[1],b.predict(changed,'ordered')[1])
    def test_unknown_key_refuses_and_group_control_is_not_novel(self):
        es=self.fixtures();b=PhaseAtlas(es[:2]);e=es[10];self.assertFalse(b.supports(e,'known_source'));np.testing.assert_array_equal(b.predict(e,'known_source')[1],np.repeat(e.state[0][None,:],4,axis=0))
    def test_overlap_refused(self):
        es=self.fixtures()
        with self.assertRaises(ValueError):audit(es[:4],es[4:8],es[4:8])
if __name__=='__main__':unittest.main()
