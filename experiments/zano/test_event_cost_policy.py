import unittest
from event_cost_policy import EventCostPolicy


class CostTests(unittest.TestCase):
    def test_exploration_measured_causality_and_refresh(self):
        p=EventCostPolicy()
        key,a,r=p.choose(1,8,2)
        self.assertEqual((a,r),("event","explore_event"))
        p.observe(key,a,200,2)
        key,a,r=p.choose(1,8,2)
        self.assertEqual((a,r),("native","explore_native"))
        p.observe(key,a,400,2)
        for _ in range(6):
            key,a,r=p.choose(1,8,2)
            self.assertEqual((a,r),("event","measured"))
            p.observe(key,a,200,2)
        key,a,r=p.choose(1,8,2)
        self.assertEqual((a,r),("native","refresh"))
        p.observe(key,a,100,2)
        self.assertEqual(p.choose(8,8,2)[1:],("event","explore_event"))
        self.assertEqual(p.choose(1,8,1)[1:],("event","explore_event"))

    def test_hysteresis_and_bad_geometry(self):
        p=EventCostPolicy()
        k,a,_=p.choose(0,4,1)
        p.observe(k,a,100,1)
        k,a,_=p.choose(0,4,1)
        p.observe(k,a,105,1)
        self.assertEqual(p.choose(0,4,1)[1],"native")
        for args in ((5,4,1),(-1,4,1),(0,0,1),(1,1,0)):
            with self.assertRaises(ValueError):
                p.choose(*args)
        with self.assertRaises(ValueError):
            p.observe(k,"event",0,1)


if __name__=="__main__":
    unittest.main()
