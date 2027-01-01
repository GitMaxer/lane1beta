"""Persistent source-complete directory: hash-addressed buckets, no field copies."""
from dataclasses import dataclass
from hashlib import sha256
from ..hkb.contract import encode
from ..purple_delta_source_20270101.persistent import get,put_many,seal,leaves

DEPTH=10
def bucket_id(key):return int.from_bytes(sha256(encode(key)).digest()[:2],"big")>>(16-DEPTH)

@dataclass(frozen=True)
class Bucket:
    records:tuple
    @property
    def seal(self):return sha256(encode(self.records)).hexdigest()

def descriptor(slot):return (hex(slot.mask),slot.proof)

def apply(root,changes):
    buckets={}
    for key,value in changes.items():
        i=bucket_id(key)
        if i not in buckets:
            b=get(root,i,DEPTH);buckets[i]=dict(b.records) if b else {}
        rows=buckets[i]
        if value is None:rows.pop(key,None)
        else:rows[key]=value
    updates={}
    for i,rows in buckets.items():
        b=Bucket(tuple(sorted(rows.items()))) if rows else None
        updates[i]=(b,b.seal if b else "")
    return put_many(root,DEPTH,updates)

def lookup(root,key):
    b=get(root,bucket_id(key),DEPTH)
    return dict(b.records).get(key) if b else None

def records(root):return {k:v for _,b in leaves(root,DEPTH) for k,v in b.records}
