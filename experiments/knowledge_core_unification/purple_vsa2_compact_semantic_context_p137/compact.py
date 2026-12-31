"""Append-only typed semantic coordinates over one HKB family."""
from dataclasses import dataclass
from hashlib import sha256
import json,re
from ..hkb.contract import name,encode

VERSION="purple.compact-context.v1"
def _wire(x):return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def _inventory(seq):
    if type(seq) is not tuple or not 1<=len(seq)<=4096 or len(set(seq))!=len(seq):
        raise ValueError("bounded distinct schema labels")
    for x in seq:name(x)
@dataclass(frozen=True)
class Registry:
    namespace:str
    family:str
    contexts:tuple
    senses:tuple
    retired:tuple=()
    def __post_init__(self):
        if type(self.namespace) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}",self.namespace):
            raise ValueError("bounded compact namespace")
        name(self.family);_inventory(self.contexts);_inventory(self.senses)
        if type(self.retired) is not tuple or tuple(sorted(set(self.retired)))!=self.retired or any(type(i) is not int or not 0<=i<len(self.senses) for i in self.retired):
            raise ValueError("canonical sense tombstones")
    def payload(self):return dict(version=VERSION,namespace=self.namespace,family=self.family,contexts=self.contexts,senses=self.senses,retired=self.retired)
    def digest(self):return sha256(_wire(self.payload())).hexdigest()
    def snapshot(self):return _wire(dict(payload=self.payload(),sha256=self.digest()))
    @classmethod
    def restore(cls,blob):
        if type(blob) is not bytes or len(blob)>2<<20:raise ValueError("bounded schema")
        d=json.loads(blob);p=d["payload"]
        if set(d)!={"payload","sha256"} or set(p)!={"version","namespace","family","contexts","senses","retired"} or p["version"]!=VERSION:
            raise ValueError("schema fields")
        r=cls(p["namespace"],p["family"],tuple(p["contexts"]),tuple(p["senses"]),tuple(p["retired"]))
        if r.snapshot()!=blob:raise ValueError("schema checksum")
        return r
    def extend(self,*,contexts=(),senses=(),expected_schema):
        if expected_schema!=self.digest():raise ValueError("stale schema")
        if type(contexts) is not tuple or type(senses) is not tuple or set(contexts)&set(self.contexts) or set(senses)&set(self.senses):
            raise ValueError("append-only ID inventory")
        return Registry(self.namespace,self.family,self.contexts+contexts,self.senses+senses,self.retired)
    def retire(self,sense,*,expected_schema):
        if expected_schema!=self.digest() or sense not in self.senses:raise ValueError("unknown/stale semantic ID")
        i=self.senses.index(sense)
        if i in self.retired:raise ValueError("retired ID")
        return Registry(self.namespace,self.family,self.contexts,self.senses,tuple(sorted((*self.retired,i))))
    def coordinate(self,context,sense,*,expected_schema):
        if expected_schema!=self.digest():raise ValueError("stale schema")
        if context not in self.contexts or sense not in self.senses:raise ValueError("unqualified context/sense")
        c=self.contexts.index(context);s=self.senses.index(sense)
        if s in self.retired:raise ValueError("retired sense")
        # No truncated digest: namespace length and delimiters make this
        # exact injective for the declared namespace and stable indices.
        return f"c{len(self.namespace)}:{self.namespace}:{c:x}:{s:x}"
    def key(self,scope,context,time,sense,actor,*,expected_schema):
        if type(time) is not int or time<0:raise ValueError("explicit observed time")
        return (name(scope),self.coordinate(context,sense,expected_schema=expected_schema),time,self.family,"agent",name(actor),"patient")
