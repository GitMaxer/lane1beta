import unittest
import numpy as np
from experiment_a6 import *

class A6Tests(unittest.TestCase):
    def test_rare_and_unknown_split(self):
        rows=make_world(263,"additive","balanced","stationary")
        count=rows["old_train"][1].sum(0)+rows["new_train"][1].sum(0)
        rare=[i for i in range(S.leaves)if i%S.levels in RARE]
        unknown=[i for i in range(S.leaves)if i%S.levels>=KNOWN]
        self.assertTrue(np.all(count[rare]==4));self.assertTrue(np.all(count[unknown]==0))
        v={i for i in unknown if rows["unknown_val"][1][:,i].any()}
        t={i for i in unknown if rows["unknown_test"][1][:,i].any()}
        self.assertFalse(v&t);self.assertEqual(len(v),32);self.assertEqual(len(t),32)
        sets={k:set(map(tuple,r[2]))for k,r in rows.items()if k!="old_shift"}
        for i,k in enumerate(sets):
            for l in list(sets)[i+1:]:self.assertFalse(sets[k]&sets[l])
    def test_local_event_and_axis(self):
        rows=make_world(263,"additive","balanced","stationary")
        x,y,_=rows["old_train"];a,b,_=rows["new_train"]
        old=local_stats(x[:128],y[:128]);st,ids=event_add(old,a[0],b[0])
        untouched=np.ones(S.leaves,dtype=bool);untouched[ids]=False
        self.assertEqual(len(ids),8)
        self.assertTrue(np.array_equal(old.raw_sum[untouched],st.raw_sum[untouched]))
        oracle=combine(old,local_stats(a[:1],b[:1]))
        np.testing.assert_array_equal(st.raw_sum,oracle.raw_sum)
        new=local_stats(a[:256],b[:256]);oldbank,grown=grow_sensor(old,new)
        self.assertTrue(np.array_equal(oldbank.a,grown.a[:,:KOLD]))
        self.assertTrue(np.array_equal(oldbank.encode(a[:16]),grown.encode(a[:16])[:,:KOLD]))
    def test_open_refusal_calibration(self):
        n=8;scores=np.zeros((n,S.labels));y=np.zeros((n,S.labels),dtype=bool)
        seen=np.ones(S.leaves,dtype=bool)
        for g,ids in enumerate(groups()[:-1]):
            seen[ids[-1]]=False
            y[:4,ids[0]]=True;y[4:,ids[-1]]=True
            scores[:4,ids[0]]=2.;scores[4:,ids[0]]=.1;scores[4:,ids[1]]=.099
        cut=calibrate_refusal(scores,y,seen);r,p=ranked_eval(scores,y,seen,cut,np.array([0]),np.array([0]))
        self.assertEqual(r["known"]["correct_accepted"],1.)
        self.assertEqual(r["unknown_refused"],1.)
        self.assertTrue(np.all(p[4:]==False))
    def test_payload_arithmetic(self):
        k=KOLD+KNEW
        num=S.p*k*8+S.leaves*KEEP*(4+8)+S.leaves*8*2+S.leaves+ k*8+(k+1)*(S.labels-S.leaves)*8
        self.assertLessEqual(num,MEMORY_BUDGET)
if __name__=="__main__":unittest.main()
