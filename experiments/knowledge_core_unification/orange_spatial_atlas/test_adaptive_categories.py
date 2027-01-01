import numpy as np
from .adaptive_categories import AdaptiveCategories

def test_novel_growth_and_frozen_anchors():
    a=AdaptiveCategories(np.eye(3)[:2],.8,3)
    assert a.observe([0,0,1])==2
    assert a.observe([0,0,-1])==-1
    assert a.observe([0,.1,.99])==2
    assert a.old_unchanged()and a.assign([[1,0,0],[0,0,1]]).tolist()==[0,2]
