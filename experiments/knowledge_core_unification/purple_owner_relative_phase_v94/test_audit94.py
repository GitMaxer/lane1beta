import copy,unittest
from audit94 import phase1,group_pair,EOS
def path(q,pos,event=True):
 return dict(prefix=q[:pos],phase=pos,broken=False,event=event,winner=q[pos]if event else None,physical='p'+str(pos),read='r'+str(pos),mask='m',scores='s'if event else None,windows=[dict(ticks=[1,2],winners=int(event))],repeat_minus_eos=-1 if q[pos]==EOS else 1,eos_margin=1 if q[pos]==EOS else -1)
def row(q,expected=None):
 return dict(paths=[path(q,i)for i in range(len(q))],ids=q,expected=q if expected is None else expected,prompt='same?',sources=[dict(slot=['same'],span=[0,5],status='QUALIFIED',source='a',direction='d',row=1)],finish='learned_eos',ticks=6,receipt='pin')
class Audit(unittest.TestCase):
 def test_true_same_prefix_not_wrong_first(self):
  a=row([10,EOS]);b=row([10,10,EOS]);self.assertTrue(group_pair(a,b)['both_actual_eventful'])
  b['paths'][0]['winner']=20;self.assertFalse(group_pair(a,b)['both_actual_same_prefix'])
 def test_eventless_not_eos(self):
  a=row([10,EOS]);b=row([10,10,EOS]);a['paths'][1].update(event=False,winner=None,scores=None)
  r=group_pair(a,b);self.assertTrue(r['both_actual_same_prefix']);self.assertFalse(r['both_actual_eventful']);self.assertIsNone(r['phase1_repeat_eos_sign_correct'])
 def test_source_scope_mismatch(self):
  a=row([10,EOS]);b=row([10,10,EOS]);b['sources'][0]['slot']=['foreign']
  with self.assertRaises(ValueError):group_pair(a,b)
if __name__=='__main__':unittest.main()
