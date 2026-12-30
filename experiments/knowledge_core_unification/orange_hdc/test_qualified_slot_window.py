import unittest
from qualified_slot_window import QualifiedSlotWindow,QueryPermit,SourceRow
class Qualified(unittest.TestCase):
 def test_revocation_and_snapshot(self):
    owner=object();scope=object();key=('scope','giver','person','Ada','north','partner');c=tuple(tuple(range(16))for _ in range(4));h='a'*64
    rows=(SourceRow(0,key,c,.5,'a',0,h,h,h),SourceRow(1,key,c,.5,'b',0,h,h,h));w=QualifiedSlotWindow(owner,rows,h);p=QueryPermit(owner,scope,key,'q',0,h,h)
    r=w.query(owner,p,lambda:p,lambda:h,lambda x:x,c);self.assertEqual(r['eligible'],[0,1]);self.assertFalse(r['execution_authority'])
    z=w.query(owner,p,lambda:p,lambda:h,lambda x:x if x.episode_id==0 else None,c);self.assertEqual(z['rejected'],[1]);self.assertEqual(z['eligible'],[0])
    def fails(fn):
        with self.assertRaises((ValueError,RuntimeError)):fn()
    fails(lambda:w.query(owner,p,lambda:None,lambda:h,lambda x:x,c));fails(lambda:w.query(owner,p,lambda:p,lambda:'b'*64,lambda x:x,c))
    cnt=[0]
    def snapshot():cnt[0]+=1;return h if cnt[0]==1 else 'b'*64
    fails(lambda:w.query(owner,p,lambda:p,snapshot,lambda x:x,c));fails(lambda:w.query(object(),p,lambda:p,lambda:h,lambda x:x,c))
    unk=QueryPermit(owner,scope,('scope','giver','person','unknown','north','partner'),'q',0,h,h)
    fails(lambda:w.query(owner,unk,lambda:unk,lambda:h,lambda x:x,c))
