import unittest
from acquisition_ledger import AcquisitionLedger
def rows(wave,i,sid,row,pair,event,target=7):
    ids=[target,50256]
    return (dict(stage="relation_ca3_write",index=i,source=sid,row=row,training_response_content_ids=[target],source_ids=[123]),dict(stage="relation_native_trace",index=i,source=sid,row=row,fact_status="QUALIFIED",actual_training_target_ids=ids,event_id=event),dict(stage="native_pair_credit",wave=wave,lesson_id=f"wave{wave}-{i}-{sid}",pair_id=pair,actual=[dict(pair_id=pair,target_position=j,target_token_id=t,prefix_ids=ids[:j])for j,t in enumerate(ids)]))
class Tests(unittest.TestCase):
    def test_repeated_source_distinct_capture(self):
        l=AcquisitionLedger()
        for w in (1,2,3):
            l.begin(w,["same-source"])
            for r in rows(w,0,"same-source",0,str(w),f"event-{w}"):l.observe(r)
            l.finish()
        l.seal();self.assertEqual(len(l.records),3);self.assertEqual({a.row for a in l.records.values()},{0});self.assertEqual(len({a.event_id for a in l.records.values()}),3)
    def test_cross_wire_rejected(self):
        l=AcquisitionLedger();l.begin(1,["a"])
        for r in rows(1,0,"b",0,"pair","event"):l.observe(r)
        with self.assertRaises(ValueError):l.finish()
        self.assertFalse(l.records)
    def test_duplicate_event_rejected(self):
        l=AcquisitionLedger()
        l.begin(1,["a"])
        for r in rows(1,0,"a",0,"p1","event"):l.observe(r)
        l.finish();l.begin(2,["a"])
        for r in rows(2,0,"a",0,"p2","event"):l.observe(r)
        with self.assertRaises(ValueError):l.finish()
        self.assertEqual(len(l.records),1)
    def test_reset_after_seal_denied(self):
        l=AcquisitionLedger();l.seal()
        with self.assertRaises(ValueError):l.begin(1,["a"])
if __name__=="__main__":unittest.main()
