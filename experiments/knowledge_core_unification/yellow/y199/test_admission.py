from contextlib import contextmanager
from contextvars import copy_context
from concurrent.futures import ThreadPoolExecutor
import asyncio
import pytest
from ziwago.organism import evaluation_ownership as E
from ziwago.cortex import spiking_language as S
from admission import EvaluationFrame

class Loop:pass
class Owner:
 def __init__(self):
  self.moe_cortex=object();self._evaluation_depth=0;self.learning_enabled=True;self.spiking_language_loop=Loop()
 @E.tracked_evaluation
 @contextmanager
 def evaluate(self,*,before=None,after=None):
  if before:before()
  old=self.learning_enabled;self.learning_enabled=False;self._evaluation_depth+=1
  try:yield self
  finally:
   if after:after()
   self._evaluation_depth-=1;self.learning_enabled=old
def test_positive_not_negative_guard():
 a=Owner();E.require_evaluation_access(a)
 with pytest.raises(RuntimeError):EvaluationFrame(a)
 a._evaluation_depth=1;a.learning_enabled=False
 with pytest.raises(RuntimeError):EvaluationFrame(a)
def test_exact_scope_and_no_credit():
 a=Owner();loop=a.spiking_language_loop
 with a.evaluate():
  L=EvaluationFrame(a);assert not L.current(a,loop)
  with S.without_prediction_credit(loop):
   assert L.current(a,loop)
   assert not L.current(a,Loop())
   S._PREDICTIONS[loop]=object()
   try:assert not L.current(a,loop)
   finally:S._PREDICTIONS.pop(loop)
  assert not L.current(a,loop)
 assert not L.current(a,loop)
def test_nested_frame_identity():
 a,b=Owner(),Owner();loop=a.spiking_language_loop
 with a.evaluate(),S.without_prediction_credit(loop):
  A=EvaluationFrame(a);assert A.current(a,loop)
  with a.evaluate():
   assert not A.current(a,loop)
   B=EvaluationFrame(a);assert B.current(a,loop)
  assert A.current(a,loop) and not B.current(a,loop)
  with b.evaluate(),S.without_prediction_credit(b.spiking_language_loop):
   assert not A.current(a,loop)
   assert EvaluationFrame(b).current(b,b.spiking_language_loop)
  assert A.current(a,loop)
def test_foreign_thread_and_stale_copy():
 a=Owner();loop=a.spiking_language_loop
 with a.evaluate(),S.without_prediction_credit(loop),ThreadPoolExecutor(1)as pool:
  L=EvaluationFrame(a);c=copy_context()
  assert not pool.submit(lambda:c.run(L.current,a,loop)).result(timeout=2)
  assert L.current(a,loop)
 assert not c.run(L.current,a,loop)
 with a.evaluate(),S.without_prediction_credit(loop):
  assert not c.run(L.current,a,loop)
def test_foreign_task_and_pre_post_frame():
 a=Owner();loop=a.spiking_language_loop;old=[]
 def outside():
  with pytest.raises(RuntimeError):EvaluationFrame(a)
 async def go():
  with a.evaluate(before=outside,after=outside),S.without_prediction_credit(loop):
   L=EvaluationFrame(a);old.append(L)
   async def foreign():return L.current(a,loop)
   assert not await asyncio.create_task(foreign())
   assert L.current(a,loop)
 asyncio.run(go());assert not old[0].current(a,loop)
