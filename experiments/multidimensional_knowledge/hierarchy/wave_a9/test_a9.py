import unittest
import numpy as np
from experiment_a9 import *

class A9Test(unittest.TestCase):
    def test_real_measurement_and_group_partition(self):
        x,y,m=source_data();self.assertEqual(x.shape,(1797,64))
        split=grouped_split(x,y,331)
        sets=[set(split[k])for k in ("train_groups","calibration_groups","test_groups")]
        self.assertFalse(sets[0]&sets[1]or sets[0]&sets[2]or sets[1]&sets[2])
        rows=[set(split[k])for k in ("old_train","rare_train","old_val","unknown_val_rows","old_test","rare_test","unknown_test_rows")]
        for i,k in enumerate(rows):
            for l in rows[i+1:]:self.assertFalse(k&l)
        rt=np.asarray(split["rare_train"]);self.assertEqual(len(rt),8)
        for c in split["rare"]:self.assertEqual(int((y[rt]==c).sum()),4)
        self.assertTrue(set(split["unknown_test"]).isdisjoint(set(split["old"]+split["rare"]+[split["unknown_val"]])))
    def test_feature_map_and_dense(self):
        x,y,_=source_data();s=grouped_split(x,y,331);i=np.r_[s["old_train"],s["rare_train"]]
        scaler=Scaler.from_train(x[s["old_train"]]);z=scaler(x[i]);m=logistic(z,y[i],True,331)
        self.assertTrue(np.isfinite(m.score(z)).all())
        v=np.r_[s["after_val"],s["unknown_val_rows"]];c=calibrate(m,scaler,x[v],y[v])
        self.assertLess(c.bytes,CAP);self.assertEqual(c.predict(x[v]).shape,(len(v),))
    def test_hybrid_never_overrides(self):
        x,y,_=source_data();s=grouped_split(x,y,331);i=np.r_[s["old_train"],s["rare_train"]]
        v=np.r_[s["after_val"],s["unknown_val_rows"]];test=np.r_[s["old_test"],s["rare_test"],s["unknown_test_rows"]]
        scaler=Scaler.from_train(x[s["old_train"]]);z=scaler(x[i])
        dense=calibrate(logistic(z,y[i],True,331),scaler,x[v],y[v]);p=conditional(z,y[i])
        h,r=fit_hybrid(dense,p,x[i],y[i],x[v],y[v],np.array(s["rare"]))
        base=dense.predict(x[test]);hybrid=h.predict(x[test]);self.assertTrue(np.array_equal(base[base>=0],hybrid[base>=0]))
        self.assertLess(h.bytes,CAP)
if __name__=="__main__":unittest.main()
