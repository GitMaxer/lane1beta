import copy,unittest
from qualification import paired
def item(key,eventful,exact,n=0):
    return dict(key=key,owner="same",clock=8+n*4,exact=exact,ranks=[{"eventful":eventful}],scoped=[],actual={"decision_ids":[1],"physical_ticks":8+n*4,"declared_recovery":{"enabled":True,"executed":bool(n),"extra_windows_per_silent_token_cap":1,"extra_windows_used":n,"extra_ticks_used":n*4}})
class TestPaired(unittest.TestCase):
    def test_gain(self):
        o=paired([item("a",False,False)],[item("a",True,True,1)])
        self.assertEqual(o["transitions"],{"exact_0_1":1,"first_eventful_0_1":1})
        self.assertEqual(o["recovery"]["extra_ticks"],4)
    def test_no_window_parity(self):
        a=item("a",True,True);o=paired([a],[copy.deepcopy(a)])
        self.assertEqual(o["recovery"]["no_window_full_parity"],1)
    def test_harm(self):
        o=paired([item("a",True,True)],[item("a",False,False,1)])
        self.assertEqual(o["transitions"]["exact_1_0"],1)
    def test_refuse_owner(self):
        b=item("a",True,True);b["owner"]="different"
        with self.assertRaises(ValueError):paired([item("a",True,True)],[b])
    def test_refuse_clock(self):
        b=item("a",True,True);b["clock"]=9
        with self.assertRaises(ValueError):paired([item("a",True,True)],[b])
    def test_refuse_unbounded(self):
        with self.assertRaises(ValueError):paired([item("a",True,True)],[item("a",True,True,4)])
if __name__=="__main__":unittest.main()
