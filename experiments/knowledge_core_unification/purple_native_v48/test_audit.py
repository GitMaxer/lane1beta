import base64, unittest, copy
import numpy as np
from audit import *
class Audit(unittest.TestCase):
    def rank(self,winner):
        s=np.zeros(50257,dtype='<f4');s[winner]=2
        b=s.tobytes()
        return dict(eventful=True,target=None,score_f32_sha256=sha(b),score_f32_b64=base64.b64encode(b).decode(),winner=winner)
    def test_hash_and_actual_winner(self):
        r=self.rank(9);self.assertEqual(int(scores(r).argmax()),9)
        r['winner']=10
        with self.assertRaises(ValueError):scores(r)
    def test_target_free(self):
        r=self.rank(9);r['target']=9
        with self.assertRaises(ValueError):scores(r)
    def test_silent_no_score(self):
        self.assertIsNone(scores(dict(eventful=False,target=None)))
    def test_margin_decomposition(self):
        s=scores(self.rank(EOS));s=s.copy();s[9]=1;s[10]=0.5
        a=contrast(s,9)
        self.assertEqual(a['content_rival'],10)
        self.assertAlmostEqual(a['target_vs_content']-a['eos_vs_content'],a['target_vs_eos'])
    def record(self,sequence,t=9):
        rr=[];ledger=[];prefix=[];silent=0
        for i,w in enumerate(sequence):
            eventful=w is not None
            rr.append(dict(eventful=eventful,winner=w,position=i,prefix=prefix.copy(),target=None,full_vocabulary_count=50257))
            ledger.append(dict(eventful=eventful,argmax=w,selected=w,position=i,vocabulary=50257,raw_eos=dict(available=eventful),status='selected_by_search' if eventful else 'no_mesh_event'))
            if eventful:prefix.append(w)
            else:silent+=1
        closed=prefix[-1:]==[EOS];exact=closed and prefix==[t,EOS]
        return dict(ranks=rr,exact=exact,actual=dict(raw_decisions=ledger,decision_count=len(rr),decision_ids=prefix,eventless_decisions=silent,learned_eos=closed,immediate_eos=prefix==[EOS],completed_correct=exact,finish_reason='learned_eos' if closed else 'no_mesh_event' if silent else 'budget'))
    def test_states(self):
        for seq,expected in [([EOS],'premature_eos'),([10,EOS],'wrong_content_closed'),([9],'correct_content_stop_unobserved'),([9,None],'correct_content_stop_unavailable'),([9,EOS],'exact_native_eos'),([None],'first_unavailable')]:
            self.assertEqual(classification(self.record(seq),9),expected)
    def test_wrong_stop_prefix_rejected(self):
        x=self.record([9,None]);x['ranks'][1]['prefix']=[10]
        with self.assertRaises(ValueError):classification(x,9)
    def test_wrong_finish_rejected(self):
        x=self.record([9,None]);x['actual']['finish_reason']='learned_eos'
        with self.assertRaises(ValueError):classification(x,9)
    def test_exact_forgery_rejected(self):
        x=self.record([10,EOS]);x['exact']=True
        with self.assertRaises(ValueError):classification(x,9)
    def test_ledger_winner_mismatch(self):
        x=self.record([9,EOS]);x['actual']['raw_decisions'][1]['selected']=10
        with self.assertRaises(ValueError):classification(x,9)
    def test_tensor_tamper(self):
        b=np.arange(3,dtype='<f4').tobytes();r={'b64':base64.b64encode(b).decode(),'dtype':'float32','shape':[3],'sha256':sha(b)}
        self.assertEqual(decode(r)[0].size,3)
        r['shape']=[4]
        with self.assertRaises(ValueError):decode(r)
if __name__=='__main__':unittest.main()
