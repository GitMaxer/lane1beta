import pytest
from .lane import admit,Receipt
from experiments.knowledge_core_unification.yellow.y456.audit import classify
import numpy as np

def test_refusal_default_and_no_authority():
 with pytest.raises(ValueError):admit(None,None,None,None,None,{})
 r=Receipt('qualified_observation','fixture','s','g','m','p','n',32,32,12,12,0.,b'',(1,4,7));assert r.delivery_permitted is False

def test_all_attempt_denominator():
 p={(i,j):np.eye(8)[i] for i in range(8) for j in range(4)};assert classify(p)['correct']==16
 del p[0,0];assert classify(p)['refused']==2 and classify(p)['attempts']==16
