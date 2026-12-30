"""Experimental positive observation of existing native evaluation scope.
Not a runtime authorization, source permit, lock or production hook.
"""
import weakref
from ziwago.organism import evaluation_ownership as E
from ziwago.cortex import spiking_language as S

class EvaluationFrame:
    """Bind the exact already active frame without keeping its owner alive."""
    __slots__=("_frame",)
    def __init__(self,owner):
        with E._LOCK:
            stack=E._OWNERS.get(id(owner))
            if not (stack and E._PROCESS and E._PROCESS[-1] is stack[-1]
                    and E._current(owner,stack)):
                raise RuntimeError("actual ready native evaluation required")
            self._frame=weakref.ref(stack[-1])
    def current(self,owner,loop):
        with E._LOCK:
            frame=self._frame()
            stack=E._OWNERS.get(id(owner))
            if not (frame is not None and stack and stack[-1] is frame
                    and E._PROCESS and E._PROCESS[-1] is frame
                    and E._current(owner,stack)
                    and getattr(owner,"spiking_language_loop",None) is loop
                    and not getattr(owner,"learning_enabled",True)
                    and loop not in S._PREDICTIONS
                    and any(item is loop for item in S._NO_PREDICTION_CREDIT.get())):
                return False
            return True
