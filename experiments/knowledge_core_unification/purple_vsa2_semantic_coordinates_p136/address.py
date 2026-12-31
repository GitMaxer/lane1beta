"""Immutable schema mapping, separate observed context and semantic coordinate."""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.contract import name,encode

@dataclass(frozen=True)
class Registry:
    namespace:str
    family:str
    senses:tuple
    def __post_init__(self):
        name(self.namespace);name(self.family)
        if type(self.senses) is not tuple or tuple(sorted(set(self.senses)))!=self.senses or not 1<=len(self.senses)<=4096:
            raise ValueError("bounded canonical authorized sense schema")
        for s in self.senses:name(s)
    def digest(self):return sha256(encode(["purple.semantic-coordinates.v1",self.namespace,self.family,self.senses])).hexdigest()
    def coordinate(self,context,sense,*,expected_schema):
        if expected_schema!=self.digest():raise ValueError("stale semantic schema")
        name(context)
        if sense not in self.senses:raise ValueError("unknown semantic type")
        return "ctx-"+sha256(encode(["purple.semantic-context.v1",self.namespace,context,sense])).hexdigest()
    def key(self,scope,context,time,sense,actor,*,expected_schema):
        if type(time) is not int or time<0:raise ValueError("explicit observed time")
        return (name(scope),self.coordinate(context,sense,expected_schema=expected_schema),time,self.family,"agent",name(actor),"patient")
