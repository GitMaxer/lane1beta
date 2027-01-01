"""Existing actual native waterfill with explicit bounded lower target margin."""
from contextlib import contextmanager
from unittest.mock import patch
import local_margin_credit as lc
from native_flat_scope import require

class LateMarginCredit(lc.CreditPolicy):
    def __init__(self,margin=.03,cap=256):
        require(type(margin)in(int,float)and margin in(.03,.1),'predeclared bounded native target margin')
        super().__init__('waterfill',cap=cap)
        self.target_margin=float(margin)
    @contextmanager
    def scope(self,loop,eos_id):
        original=lc.waterfill
        def bounded(scores,target,norm,budget,margin=.1):
            h,cert=original(scores,target,norm,budget,margin=self.target_margin)
            cert['requested_target_margin']=self.target_margin
            return h,cert
        with patch.object(lc,'waterfill',bounded):
            with super().scope(loop,eos_id):yield
