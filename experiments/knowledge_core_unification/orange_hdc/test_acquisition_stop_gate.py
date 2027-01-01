import copy
import unittest
from acquisition_stop_gate import train_gate
class Gate(unittest.TestCase):
    def test_exact_train_no_held(self):
        row=dict(correct=True,finish='learned_eos',preparation=[{'bound':True,'actual_source_ids':[3,4]}],expected_ids=[11,50256],
                 rows=[dict(eventful=True,target=11,winner=11,target_margin=.03),dict(eventful=True,target=50256,winner=50256,target_margin=.01)])
        train=('train-a','train-b');y={s:copy.deepcopy(row)for s in train};facts={s:dict(current=True,source_bpe=[3,4])for s in train}
        self.assertTrue(train_gate(y,train,facts))
        for key,val in (('eventful',False),('target_margin',0),('winner',13)):
            z=copy.deepcopy(y);z['train-a']['rows'][0][key]=val;self.assertFalse(train_gate(z,train,facts))
        z=copy.deepcopy(y);z['train-a']['preparation'][0]['bound']=False;self.assertFalse(train_gate(z,train,facts))
        bad=copy.deepcopy(facts);bad['train-a']['current']=False;self.assertFalse(train_gate(y,train,bad))
        bad=copy.deepcopy(facts);bad['train-a']['source_bpe']=[4,3];self.assertFalse(train_gate(y,train,bad))
        with self.assertRaises(ValueError):train_gate({**y,'held-x':row},train,facts)
        with self.assertRaises(ValueError):train_gate({'held-x':row},('held-x',),{'held-x':facts['train-a']})
