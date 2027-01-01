"""Explicit admission of the research structural gate to unchanged Walsh read logic."""
from ..hkb.contract import require
from ..purple_compact_sole_jan01.gate import CompactIssued
from ..purple_compact_walsh_jan01.walsh import WalshCache
from ..purple_compact_walsh_jan01.session import WalshSession
from .gate import StructuralGate
class StructuralSession(WalshSession):
    def __init__(self,issued,cache):
        require(type(issued)is CompactIssued and type(issued.gate)is StructuralGate and issued.current()and type(cache)is WalshCache,'qualified sole structural issuance')
        self.issued=issued;self.cache=cache
