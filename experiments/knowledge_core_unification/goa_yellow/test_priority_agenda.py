"""Transactional metering and independently sorted priority parity."""
import unittest
from random import Random

try:
    from .priority_agenda import PriorityAgenda,SlotPriority,AgendaExhausted
except ImportError:
    from priority_agenda import PriorityAgenda,SlotPriority,AgendaExhausted


class Meter:
    def __init__(self):self.work=0;self.cap=10**9;self.by={}
    def charge(self,kind,n):
        if self.work+n>self.cap:return False
        self.work+=n;self.by[kind]=self.by.get(kind,0)+n;return True


def independent_aggregate(key,rows):
    return SlotPriority(key,any(r[0]for r in rows),rows[0][1],min(r[2]for r in rows),max(r[3]for r in rows),len(rows))


def priority(a,policy):
    if policy=="structural":return (-int(a.guard),-a.waiters,-int(a.functional),a.remaining_hops,-a.deepest,a.key)
    if policy=="depth":return (-a.deepest,a.remaining_hops,-int(a.guard),a.key)
    return (a.deepest,-int(a.guard),-a.waiters,a.key)


class AgendaTests(unittest.TestCase):
    def test_randomized_parity_all_orders(self):
        for policy in("structural","depth","breadth"):
            rng=Random(1701);meter=Meter();a=PriorityAgenda(policy,meter.charge);raw={}
            for i in range(2500):
                key=(f"v{rng.randrange(70)}",f"r{rng.randrange(3)}")
                act=rng.randrange(5)
                if act<=2:
                    functional=raw[key][0][1]if key in raw else bool(rng.randrange(2))
                    row=(bool(rng.randrange(4)==0),functional,rng.randrange(1,5),rng.randrange(-1,5))
                    raw.setdefault(key,[]).append(row)
                    got=a.add_consumer(key,guard=row[0],functional=row[1],remaining_hops=row[2],depth=row[3])
                    self.assertEqual(got,independent_aggregate(key,raw[key]))
                elif act==3:
                    expected=min((independent_aggregate(k,v)for k,v in raw.items()),key=lambda x:priority(x,policy),default=None)
                    got=a.pop();self.assertEqual(got,expected)
                    if expected:del raw[expected.key]
                else:
                    got=a.discard(key)
                    self.assertEqual(got,independent_aggregate(key,raw[key])if key in raw else None)
                    raw.pop(key,None)
                self.assertTrue(a.debug_validate())
                self.assertEqual(len(a),len(raw))
                self.assertEqual(a.stats.work_units,meter.work)
                self.assertEqual(a.stats.stale_pops,0)
            expected=tuple(sorted((independent_aggregate(k,v)for k,v in raw.items()),key=lambda x:priority(x,policy)))
            self.assertEqual(tuple(a.pop()for _ in range(len(a))),expected)

    def test_transaction_cutoffs_each_operation(self):
        for policy in("structural","depth","breadth"):
            def make():
                m=Meter();a=PriorityAgenda(policy,m.charge)
                for i in range(12):a.add_consumer((str(i),"r"),guard=False,functional=True,remaining_hops=3,depth=i%4)
                return m,a
            ops=(lambda a:a.add_consumer(("new","r"),guard=True,functional=True,remaining_hops=1,depth=4),
                 lambda a:a.add_consumer(("11","r"),guard=True,functional=True,remaining_hops=1,depth=4),
                 lambda a:a.pop(),lambda a:a.discard(("3","r")))
            for op in ops:
                m,a=make();prior=m.work;op(a);cost=m.work-prior;success=a.debug_snapshot()
                for extra in range(cost):
                    m,a=make();prior=m.work;before=a.debug_snapshot();m.cap=prior+extra
                    with self.assertRaises(AgendaExhausted):op(a)
                    self.assertEqual(a.debug_snapshot(),before)
                    self.assertTrue(a.debug_validate())
                    self.assertLessEqual(m.work,m.cap)
                    self.assertEqual(m.work,a.stats.work_units)
                m,a=make();m.cap=m.work+cost;op(a)
                self.assertEqual(a.debug_snapshot(),success)

    def test_priority_update_downward_breadth(self):
        m=Meter();a=PriorityAgenda("breadth",m.charge)
        a.add_consumer(("a","r"),guard=False,functional=True,remaining_hops=4,depth=0)
        a.add_consumer(("b","r"),guard=False,functional=True,remaining_hops=3,depth=1)
        self.assertEqual(a.peek().key,("a","r"))
        a.add_consumer(("a","r"),guard=False,functional=True,remaining_hops=1,depth=3)
        self.assertEqual(a.peek().key,("b","r"))
        self.assertTrue(a.debug_validate())

    def test_nonmonotone_schema_and_shape_reject(self):
        m=Meter();a=PriorityAgenda("structural",m.charge,max_slots=1)
        original=SlotPriority(("a","r"),False,True,3,0,1)
        a.upsert(original)
        for bad in(SlotPriority(("a","r"),True,True,3,0,1),
                    SlotPriority(("a","r"),False,False,3,0,2),
                    SlotPriority(("a","r"),False,True,4,0,2),
                    SlotPriority(("b","r"),False,True,3,0,1)):
            with self.assertRaises(ValueError):a.upsert(bad)
            self.assertEqual(a.debug_snapshot(),(original,))
        self.assertTrue(a.debug_validate())

    def test_no_stale_amplification(self):
        m=Meter();a=PriorityAgenda("structural",m.charge,max_slots=2)
        for i in range(3000):a.add_consumer(("a","r"),guard=False,functional=True,remaining_hops=2,depth=1)
        self.assertEqual(len(a),1)
        self.assertEqual(a.pop().waiters,3000)
        self.assertEqual(a.stats.stale_pops,0)


if __name__=="__main__":
    unittest.main()
