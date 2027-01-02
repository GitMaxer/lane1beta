import unittest
from feedback_credit import select_blocks
def row(p,values,contexts):
    m={k:dict(mean_score=v,load=1.,atp_drop=.001) for k,v in values.items()}
    return dict(phase=p,metrics=m,context_retention={k:contexts.get(k,(3,3)) for k in m})
class TestFeedback(unittest.TestCase):
    def test_strict_winner(self):
        cand={'a':(0,'p',1.),'b':(0,'p',.5),'c':(1,'p',1.)}
        r=[row(p,dict(base=0.,a=.2,b=.1,c=.3),{'c':(2,3)}) for p in (1,2)]
        w,d=select_blocks(dict(rows=r),cand,2)
        self.assertEqual([x['arm'] for x in w],['a'])
    def test_one_phase_and_empty(self):
        r=[row(1,dict(base=0.,a=.2),{'a':(0,0)}),row(2,dict(base=0.,a=0.),{'a':(0,0)})]
        self.assertFalse(select_blocks(dict(rows=r),{'a':(0,'p',1.)},1)[0])
    def test_nonaddition(self):
        r=[row(p,dict(base=0.,a=.1,b=.1),{}) for p in (1,2)]
        w,_=select_blocks(dict(rows=r),{'a':(0,'p',1.),'b':(1,'p',1.)},2)
        self.assertEqual(len(w),2) # proposal only; no assertion joint gain
if __name__=='__main__':unittest.main()
