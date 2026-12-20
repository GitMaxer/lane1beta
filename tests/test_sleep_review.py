import unittest,tempfile
from pathlib import Path
import numpy as np
import torch
from ziwago.scco.sleep_review import SleepReview,ReviewPolicy
from ziwago.scco.adaptive_runtime import Engram
from test_functional_credit import scout
from test_scco_integration import differences

def history():
    m=scout()
    for c in m.banks[0]['contacts'][0].values():c.weight=1.65
    sp=[];ch=[];records=[]
    for phase,n in enumerate((24,24,72)):
        for i in range(n):
            y=i%2;start=len(sp);state=[[.7,.3,0]]*2 if phase==1 else [[.95,.05,0]]*2
            for k in range(13):
                x=np.zeros((2,4),dtype=np.uint8)
                if k==0:x[0,[y,3]]=1
                if k==3:x[0,2]=1
                sp.append(x);ch.append(state)
            records.append(dict(begin=start,prefix_end=start+4,end=start+6,target=y))
    # trim trailing quiet ticks at end of each requested replay, but retain gaps internally
    return m,np.stack(sp),np.asarray(ch),np.arange(1,len(sp)+1),records

def attempt(q,m,sp,ch,t,r,n,fit=24):
    end=r[n-1]['end'];return q.review(m,sp[:end],ch[:end],t[:end],r[:n],fit,2,1,last=True)

class SleepReviewTests(unittest.TestCase):
    def test_gate_and_persisted_reassessment(self):
        torch.set_num_threads(1);m,sp,ch,t,r=history();before=m.snapshot();q=SleepReview(m)
        n=r[47]['end'];q.observe_host(n,'awake',.9)
        self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'physiology_blocked');self.assertEqual(q.charged,0)
        q.observe_host(n+1,'nrem',.4);self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'physiology_blocked')
        q.observe_host(n+2,'nrem',.9);first=attempt(q,m,sp,ch,t,r,48)
        self.assertEqual(first['status'],'reviewed');self.assertEqual(q.pending,[4,5,6]);self.assertEqual(q.selected,[])
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'q.json';q.save(p);q2=SleepReview.load(m,p);self.assertEqual(q.state(),q2.state());q=q2
            self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'no_new_evidence')
            for k in range(n+3,r[-1]['end']+1):q.observe_host(k,'awake',.9)
            q.observe_host(r[-1]['end']+1,'nrem',.9);second=attempt(q,m,sp,ch,t,r,120)
            self.assertEqual(second['status'],'reviewed');self.assertEqual(len(q.selected),1);self.assertIn(q.selected[0],[4,5]);self.assertEqual(q.pending,[6]);self.assertEqual(q.attempts,2);self.assertEqual(q.charged,n+r[-1]['end'])
        self.assertEqual(differences(before,m.snapshot()),[])
    def test_budget_and_history_cap(self):
        m,sp,ch,t,r=history();n=r[47]['end'];q=SleepReview(m,ReviewPolicy(max_ticks=100));q.observe_host(n,'nrem',.9)
        self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'history_too_long');self.assertEqual(q.charged,0)
        q=SleepReview(m,ReviewPolicy(max_ticks=n,replenish=1));q.observe_host(n,'nrem',.9);q.credit=n-1
        self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'budget_blocked');q.observe_host(n+1,'nrem',.9)
        self.assertEqual(q.credit,n);self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'reviewed');self.assertEqual(q.credit,0)
    def test_future_and_clock_rejected(self):
        m,sp,ch,t,r=history();q=SleepReview(m);q.observe_host(1,'nrem',.9)
        with self.assertRaises(ValueError):attempt(q,m,sp,ch,t,r,48)
        with self.assertRaises(ValueError):q.observe_host(3,'nrem',.9)
        self.assertEqual(q.charged,0)
    def test_graph_change_and_tamper(self):
        m,*_=history();q=SleepReview(m)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'q.json';q.save(p);m.banks[0]['contacts'][0][(0,2)].weight+=.1
            with self.assertRaises(ValueError):SleepReview.load(m,p)
            p.write_text(p.read_text().replace('8192','8193'))
            with self.assertRaises(ValueError):SleepReview.load(m,p)
    def test_failed_attempt_charged_and_source_unchanged(self):
        m,sp,ch,t,r=history();before=m.snapshot();q=SleepReview(m);n=r[47]['end'];q.observe_host(n,'nrem',.9)
        bad=sp.copy();bad[0,0,0]=2
        with self.assertRaises(ValueError):attempt(q,m,bad,ch,t,r,48)
        self.assertEqual(q.charged,n);self.assertEqual(q.attempts,1);self.assertEqual(attempt(q,m,sp,ch,t,r,48)['status'],'no_new_evidence');self.assertEqual(differences(before,m.snapshot()),[])
    def test_capacity(self):
        m,*_=history()
        with self.assertRaises(ValueError):SleepReview(m,ReviewPolicy(capacity=2))

if __name__=='__main__':unittest.main()
