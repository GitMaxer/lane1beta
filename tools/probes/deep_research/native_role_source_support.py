"""Research V645: query-role support from a pinned active source inventory.

A role locator is input only. Source membership does not establish that the
spiking decoder acquired an answer. Missing/ambiguous roles must never be
made unique by a source-known filler; no answer or output-route fields.
"""
from __future__ import annotations
from dataclasses import dataclass
from .native_contextual_role import _fingerprints
import re
SHA=re.compile(r"^[0-9a-f]{64}$")
@dataclass(frozen=True)
class RoleSource:
    key:str
    role:str
    head:str

@dataclass(frozen=True)
class RoleSourceInventory:
    rows:tuple[RoleSource,...]
    @staticmethod
    def from_rows(rows):
        r=tuple(rows)
        if len(r)>4096 or any(type(x) is not RoleSource or not x.key or not SHA.fullmatch(x.role) or not SHA.fullmatch(x.head) for x in r):
            raise ValueError("invalid active source receipt view")
        if len(set(r))!=len(r):raise ValueError("duplicate source receipt")
        return RoleSourceInventory(r)
    def observe_role(self,vectors,position,*,local_status):
        tokens=_fingerprints(vectors)
        if position is None:
            if local_status=="unique":raise ValueError("missing unique role")
            return dict(status="unresolved_role",local_status=local_status,matched_heads=[])
        if type(position) is not int or not 0<=position<len(tokens) or local_status!="unique":
            raise ValueError("unqualified input role localization")
        rows=[r for r in self.rows if r.role==tokens[position]]
        h=sorted(r.head for r in rows)
        # Multiple active records, even with same key, are not a single
        # qualified source head. Lifecycle resolved upstream, not here.
        s="supported" if len(rows)==1 else "unobserved" if not rows else "conflicting"
        return dict(status=s,local_status=local_status,matched_heads=h,position=position)
