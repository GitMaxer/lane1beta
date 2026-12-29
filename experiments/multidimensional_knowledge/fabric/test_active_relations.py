import unittest
from active_relations import *
class Tests(unittest.TestCase):
    def test_splits(self):
        for seed in SEEDS:
            splits,labels=world(seed)
            self.assertEqual(list(map(len,splits)),[12,20,10,18])
            self.assertEqual(len(set(sum(splits,()))),60)
    def test_one_axis(self):
        x=[(a,b,c) for a,b,c in product(range(4),range(5),range(3))]
        rows=[(z,s,(z[0],)*6) for z in x[:30] for s in range(2)]
        bank=fit(rows); self.assertEqual(predict(bank,(0,4,2)),(0,)*6)
        self.assertEqual(predict(bank,(3,4,2)),(None,)*6)
    def test_conflict(self):
        rows=[((0,0,0),0,(1,)*6),((0,0,0),1,(2,)*6)]
        self.assertEqual(predict(fit(rows),(0,0,0)),(None,)*6)
    def test_target_blind(self):
        splits,labels=world(SEEDS[0])
        a,_=sequence(SEEDS[0],'active',labels,splits)
        labels.update({x:((100,)*6,(200,)*6) for x in splits[2]+splits[3]})
        b,_=sequence(SEEDS[0],'active',labels,splits)
        self.assertEqual(a,b)
if __name__=='__main__': unittest.main()
