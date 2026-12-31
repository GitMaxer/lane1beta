import unittest
import numpy as np
from hashlib import sha256
from .goal_operator_guard import GoalExample,fit
class TestGoalOperator(unittest.TestCase):
    def test_numeric_observed_guard(self):
        v=np.eye(64)
        def group(part,start):
            out=[]
            for i in range(6):
                a=v[start+i]
                for label,seq in [('positive',[v[0],a]),('negative',[v[1],a]),('unknown',[v[2],a])]:
                    out.append(GoalExample(f'{part}:{i}',sha256(f'{part}:{i}:{label}'.encode()).hexdigest(),tuple(tuple(x) for x in seq),label))
            return out
        m=fit(group('fit',10),group('cal',20))
        self.assertEqual(m.predict([v[0],v[30]]),'positive');self.assertEqual(m.predict([v[1],v[30]]),'negative')
        self.assertEqual(m.predict([v[2],v[30]]),'unknown');self.assertEqual(m.predict([v[30]]),'unknown')
