import copy
import unittest
from audit import check_call,comparison,aggregate
def fixture(mode="stock",retry=False,changed=False):
    first=dict(ticks=4,frames=["x"]*4,event=False,onset=True,stop=mode!="stock",refractory=False)
    if changed:first["frames"]=["y"]*4
    extra=dict(ticks=4,frames=["z"]*4,event=True,onset=False,stop=True,refractory=False)
    g=[first]+([extra]if retry else [])
    r=dict(frames=list(range(4*len(g))),vocab=50257,prefix=[],capture=dict(encoded="e",mixed="m",before="b"),read="r"+str(retry),logits="l"+str(retry))
    return dict(key="A",mode=mode,before="same",after="different",decisions=[1],groups=[g],reads=[r],outside=[],ticks=4*len(g),extra=int(retry),extra_ticks=4*int(retry),first=retry,eventful=retry,eos=False,exact=False)
class Tests(unittest.TestCase):
    def test_receipt(self):
        for x in (fixture(),fixture("first_only"),fixture("cap1",True)):check_call(x)
    def test_actual_frame_count(self):
        x=fixture();x["ticks"]=3
        with self.assertRaises(AssertionError):check_call(x)
    def test_forbid_second_onset(self):
        x=fixture("cap1",True);x["groups"][0][1]["onset"]=True
        with self.assertRaises(AssertionError):check_call(x)
    def test_forbid_retry_after_event(self):
        x=fixture("cap1",True);x["groups"][0][0]["event"]=True
        with self.assertRaises(AssertionError):check_call(x)
    def test_first_only_cannot_retry(self):
        with self.assertRaises(AssertionError):check_call(fixture("first_only",True))
    def test_first_receipt_equal_but_read_changes(self):
        r=comparison(fixture("first_only"),fixture("cap1",True))
        self.assertEqual((r["eligible"],r["frame_equal"],r["whole_read_equal"]),(1,1,0))
    def test_differing_policy_is_not_frame_equality(self):
        r=comparison(fixture(),fixture("first_only",changed=True))
        self.assertEqual((r["frame_equal"],r["tick_equal"]),(0,1))
    def test_owner_and_prefix(self):
        x=fixture();y=fixture();y["before"]="other"
        with self.assertRaises(AssertionError):comparison(x,y)
        y["before"]="same";y["reads"][0]["prefix"]=[42]
        self.assertEqual(comparison(x,y)["eligible"],0)
    def test_budget(self):
        q=aggregate([fixture(),fixture("cap1",True)])
        self.assertEqual((q["ticks"],q["extra_ticks"],q["extra"]),(12,4,1))
    def test_unequal_history_cannot_be_compared(self):
        x=fixture();y=fixture("first_only",changed=True)
        for z in (x,y):
            z["groups"].append(copy.deepcopy(z["groups"][0]))
            z["reads"].append(dict(z["reads"][0],prefix=[1]))
        self.assertEqual(comparison(x,y)["eligible"],1)
if __name__=="__main__":unittest.main()
