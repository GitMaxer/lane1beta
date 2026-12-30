import copy,unittest
from qualification import check_caps
def sample():
    ids=[f"source{i:02}"for i in range(24)]
    waves=[];receipts=[]
    for i in range(1,7):
        a=dict(expected_positions=48,physical_ticks=240,scored=48,eventless=0,lessons=ids)
        waves.append(dict(wave=i,actual=a,fact_counts=dict(events=24*i,facts=12,quarantined=False),credit=[None]*48,traces=[None]*24,source_rows=8))
        receipts.append(dict(wave=i,actual_windows=48,actual_decoder_ticks=192,total_training_ticks=240,source_caps=[[k,4 if (j+i)%2==0 else 20]for j,k in enumerate(ids)]))
    return dict(variant="native_mixed_basal_cap",route="context",train_cap="mixed_20_4",credit="stock",release=False,waves=waves,native_train_receipts=receipts)
class TestBalance(unittest.TestCase):
    def test_exact_balance(self):check_caps(sample())
    def test_wrong_assignment_refused(self):
        d=sample();d["native_train_receipts"][0]["source_caps"][0][1]=4
        with self.assertRaises(ValueError):check_caps(d)
    def test_extra_ticks_refused(self):
        d=sample();d["native_train_receipts"][0]["actual_decoder_ticks"]=196
        with self.assertRaises(ValueError):check_caps(d)
    def test_duplicate_source_refused(self):
        d=sample();d["waves"][0]["actual"]["lessons"][0]=d["waves"][0]["actual"]["lessons"][1]
        with self.assertRaises(ValueError):check_caps(d)
if __name__=="__main__":unittest.main()
