"""M132 trusted process-owned current physical domain authority.
Validate immutable geometry/inventory at installation. Cache exact current
domain field/proof; candidate queries and requalification use authoritative
generation and recompute local pair matching, not full source hashes.
Lifecycle edits revalidate/replace entire snapshot and invalidate old
pins. Not protection against arbitrary Python memory mutation.
"""
from copy import deepcopy
from dataclasses import dataclass
from .physical_domain_inventory import DomainReceipt,verify,add,revoke,_point,_seal
from .intervention_geometry import _pin

@dataclass(frozen=True)
class Pin:
    geometry:str
    inventory:str
    generation:int

class DomainAuthority:
    __slots__=('__geometry','__inventory','__pin','__cache')
    def __init__(self,geometry,owner,*,expected_geometry,expected_owner):
        verify(geometry,owner,expected_geometry,expected_owner)
        self.__geometry=deepcopy(geometry);self.__inventory=deepcopy(owner);self.__pin=Pin(expected_geometry,expected_owner,0);self.__cache={}
        self.__prepare()
    def pin(self):return self.__pin
    def __prepare(self):
        p=self.__pin;g=self.__geometry;o=self.__inventory
        self.__cache={}
        if o.blocked:return
        verify(g,o,p.geometry,p.inventory)
        for d in range(len(g.centers)):
            v=o.field(d)
            if v is not None:self.__cache[d]=(v,o.proof(d))
    def admit(self,x,y,*,expected_pin):
        p=self.__pin;g=self.__geometry
        if p!=expected_pin or self.__inventory.blocked:return None
        try:d=g.match(x,y)
        except ValueError:return None
        if d not in self.__cache:return None
        v,proof=self.__cache[d];pair=_pin((_point(x,len(g.center)),_point(y,len(g.center))))
        return _seal(DomainReceipt(p.geometry,p.inventory,pair,d,v,proof))
    def witness(self,source,x,y,*,expected_pin):
        """Exact witnessed SUPPORT frames; no caller-supplied domain."""
        p=self.__pin
        if p!=expected_pin or self.__inventory.blocked:return None
        try:v=next((v for v in self.__inventory.observations if v.source==source),None);q=self.admit(x,y,expected_pin=p)
        except ValueError:return None
        if v is None or q is None or v.domain!=q.domain:return None
        try:return q if v.before==_point(x,len(self.__geometry.center)) and v.after==_point(y,len(self.__geometry.center)) else None
        except ValueError:return None
    def resolve(self,receipt,x,y,*,expected_pin,expected_receipt):
        p=self.__pin
        if expected_pin!=p or type(receipt)is not DomainReceipt or receipt.geometry_pin!=p.geometry or receipt.owner_pin!=p.inventory or receipt._seal!=receipt.digest() or receipt.digest()!=expected_receipt:return None
        q=self.admit(x,y,expected_pin=p)
        return receipt.field if q==receipt else None
    def add(self,source,participant,x,y,*,expected_pin):
        p=self.__pin
        if expected_pin!=p:raise ValueError('stale physical inventory generation')
        new=add(self.__geometry,self.__inventory,source,participant,x,y,expected_geometry=p.geometry,expected_owner=p.inventory)
        if new is None:return None
        self.__inventory=new;self.__pin=Pin(p.geometry,new.digest(),p.generation+1);self.__prepare();return self.__pin
    def revoke(self,source,*,expected_pin):
        p=self.__pin
        if expected_pin!=p:raise ValueError('stale physical inventory generation')
        new=revoke(self.__geometry,self.__inventory,source,expected_geometry=p.geometry,expected_owner=p.inventory)
        self.__inventory=new;self.__pin=Pin(p.geometry,new.digest(),p.generation+1);self.__prepare();return self.__pin
