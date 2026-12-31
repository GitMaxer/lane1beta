"""Experimental explicit monotone live source session; default Session untouched."""
from ..y357.session import Session
from ..y364.gateway import MonotoneCurrentM
class MonotoneSession(Session):
    def __init__(self,core,memory):
        super().__init__(core,memory)
        self._M=MonotoneCurrentM(memory,self._native)
