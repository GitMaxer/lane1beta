import contextvars
import asyncio
import threading
import unittest
from test_binding import tree, step, profile, eq
from ziwago.core.dendritic_binding import current_binding
from revocable_binding import RevocableBinding

class LeaseTests(unittest.TestCase):
    def lease(self,t,**kwargs):
        return RevocableBinding((t,),profile(6),mode="typed",grant=True,**kwargs)
    def test_stale_copy_exact_stock(self):
        t,u=tree(),tree()
        a=self.lease(t)
        with a.activate():
            step(t)
            ctx=contextvars.copy_context()
        step(u)
        self.assertTrue(eq(t,u))
        self.assertTrue((ctx.run(step,t)==step(u)).all())
        self.assertTrue(eq(t,u));self.assertEqual(len(a.rows),1)
        self.assertEqual(a.status,"closed")
        with self.assertRaises(RuntimeError):
            with a.activate(): pass
    def test_d7_qualified_then_exhaustion(self):
        t=tree();a=self.lease(t,max_rows=2)
        with a.activate():
            step(t);step(t);self.assertIsNone(current_binding(t));step(t)
        self.assertEqual(len(a.rows),2)
        self.assertEqual(a.rows[0]["shift"][6],0)
        self.assertGreater(a.rows[1]["shift"][6],0)
        self.assertEqual(a.status,"exhausted")
        rows=a.rows;rows[1]["shift"][6]=-100
        self.assertGreater(a.rows[1]["shift"][6],0)
    def test_other_task_and_thread(self):
        t=tree();a=self.lease(t)
        async def child():
            self.assertIsNone(current_binding(t))
        async def wrong_actor():
            # A lease constructed in a task must be activated there.
            b=self.lease(t)
            with b.activate():
                await asyncio.create_task(child())
                out=[];ctx=contextvars.copy_context()
                th=threading.Thread(target=lambda:out.append(ctx.run(current_binding,t)))
                th.start();th.join()
                self.assertEqual(out,[None]);self.assertEqual(b.rows,())
                self.assertIs(current_binding(t),b)
        asyncio.run(wrong_actor())
    def test_nested_and_foreign(self):
        t,u=tree(),tree();a,b=self.lease(t),self.lease(u)
        with a.activate():
            self.assertIsNone(current_binding(u))
            with b.activate():
                self.assertIsNone(current_binding(t));step(u)
            self.assertIs(current_binding(t),a);step(t)
        self.assertEqual(len(a.rows),1);self.assertEqual(len(b.rows),1)
    def test_bad_budget_and_owner(self):
        t=tree()
        for v in (0,-1,65537,True,1.0):
            with self.assertRaises(ValueError):self.lease(t,max_rows=v)
        with self.assertRaises(ValueError):RevocableBinding((object(),),profile(),mode="typed")
    def test_exception_and_reuse(self):
        t=tree();a=self.lease(t)
        with self.assertRaises(RuntimeError):
            with a.activate():
                step(t)
                raise RuntimeError("abort")
        self.assertIsNone(current_binding(t));self.assertEqual(len(a.rows),1)
        with self.assertRaises(RuntimeError):
            with a.activate():pass

if __name__=="__main__":unittest.main()
