"""Remove redundant complete-generation hashes, not source validation.

Issued.current() already recomputes the exact content generation and checks
source Guard. Pin original generation/epoch/root and exact internal page
identity+stored digest; do not hash the same page a second time. No cached
boolean, no epoch-only shortcut, no caller-supplied certificate. Both ends of
every query execute the actual complete-generation check.
"""
from .session import Session
from ..purple_hkb_public_interface_jan01.interface import BodyInterface
from ..purple_hkb_delta_issuance_jan01.directory import seal
class SessionV2(Session):
    def current(self):
        try:
            g=self.g;i=self.issued;epoch,gen,directory=self.pin
            return ((self.body.gate if type(self.body)is BodyInterface else self.body)is g
                and self.body.owner is self.owner and g.owner is self.owner
                and g.issued is i and i.current() and i.memory is self.m
                and i.epoch==epoch==self.owner._atlas.epoch and i.generation==gen
                and i.root is self.root and g._source_root is self.root and seal(i.root)==directory
                and i.pages is self.pages and len(g._page_pins)==len(self._pins)
                and all(g._page_pins.get(k,(None,None))[0]is p and g._page_pins[k][1]==h for k,p,h in self._pins))
        except (ValueError,TypeError,AttributeError,KeyError):return False
