"""Experimental strict type-first local adaptive subspaces.

The caller supplies observed type memberships. They are NOT inferred from target
IDs or from the vector; unknown types refuse. SpaceGraph discovers local
subspaces and transition operators *inside* each supplied type, so two
geometrically coincident categories cannot overwrite each other's routes.
The prototype has no external identity authority, writer, or native hook.
"""
from dataclasses import dataclass
from types import MappingProxyType
from .discovery import Trace,independent
from .operators import SpaceGraph,Prediction

@dataclass(frozen=True)
class TypedTrace:
    category:str
    trace:Trace
    def __post_init__(self):
        if type(self.category) is not str or not self.category or len(self.category.encode('utf8'))>256 or type(self.trace) is not Trace:
            raise ValueError('bounded supplied type and exact trace required')

class TypedSpaceBank:
    def __init__(self,fit,calibration,*,max_types=16):
        if type(max_types) is not int or not 1<=max_types<=64 or type(fit) is not tuple or type(calibration) is not tuple or any(type(t) is not TypedTrace for t in fit+calibration):
            raise ValueError('bounded typed trace collections required')
        # Single global independence check BEFORE partitioning. Relabeling an
        # old episode cannot turn it into a fresh calibration source.
        independent(tuple(t.trace for t in fit),tuple(t.trace for t in calibration))
        keys=sorted({t.category for t in fit+calibration})
        if len(keys)>max_types:raise ValueError('typed allocation cap')
        self.graphs=MappingProxyType({k:SpaceGraph(tuple(t.trace for t in fit if t.category==k),tuple(t.trace for t in calibration if t.category==k),neighborhood=True,shared=True,quadratic=True,consistent=True) for k in keys if any(t.category==k for t in fit) and any(t.category==k for t in calibration)})
    @property
    def spaces(self):return sum(len(g.book.spaces)for g in self.graphs.values())
    @property
    def links(self):return sum(len(g.links)for g in self.graphs.values())
    def predict(self,category,signal,steps=1):
        if type(category) is not str or category not in self.graphs:return Prediction('unqualified_type')
        return self.graphs[category].predict(signal,steps)
