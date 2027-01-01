import unittest,dataclasses
from qualified_slot_window import SourceRow,QueryPermit
from strict_qualified_slot_window import StrictSlotWindow
class Strict(unittest.TestCase):
 def test_fact_revival_scope(self):
    o=object();s=object();k=('scope','giver','person','Ada','north','partner');c=tuple(tuple(range(16))for _ in range(4));h='a'*64;f='b'*64
    rows=(SourceRow(0,k,c,.5,'a',0,h,f,h),SourceRow(1,k,c,.5,'b',0,h,f,h),SourceRow(2,k,c,.5,'c',0,h,h,h));w=StrictSlotWindow.build(o,rows,h);p=QueryPermit(o,s,k,'query',0,h,f)
    r=w.query(o,p,lambda:p,lambda:h,lambda x:x,c);self.assertEqual(r['eligible'],[0,1]);self.assertEqual(r['fact_mismatch'],[2])
    z=w.query(o,p,lambda:p,lambda:h,lambda x:None,c);self.assertEqual(z['hits'],[]);self.assertEqual(z['stale'],[0,1])
    state={0:0,1:0}
    def revive(x):state[x.episode_id]+=1;return x if state[x.episode_id]>1 else None
    with self.assertRaises((ValueError,RuntimeError)):w.query(o,p,lambda:p,lambda:h,revive,c)
    state={0:0,1:0}
    def revoke(x):state[x.episode_id]+=1;return x if state[x.episode_id]==1 else None
    with self.assertRaises((ValueError,RuntimeError)):w.query(o,p,lambda:p,lambda:h,revoke,c)
    with self.assertRaises((ValueError,RuntimeError)):StrictSlotWindow.build(o,(dataclasses.replace(rows[0],salience=float('nan')),),h)
    with self.assertRaises(dataclasses.FrozenInstanceError):w.source_pin='c'*64
