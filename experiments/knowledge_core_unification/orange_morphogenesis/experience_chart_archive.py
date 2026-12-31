"""Read-only qualification of a compact numerical chart against the existing
ExperienceCore/HKB source authority. No chart owner, new factual claim,
runtime activation or concurrency lock. Caller supplies the exact current
generation and original dependencies; unrelated revisions permit explicit
requalification, a changed dependent receipt invalidates the record.
"""
from hashlib import sha256
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import encode,decode,name,require
from .compact_chart_archive import pack,unpack,_digest

def current_dependency_pin(core,receipts,*,expected_generation,scope,context,model_pin):
    if type(core)is not ExperienceCore:raise ValueError('existing experience authority required')
    _digest(expected_generation);_digest(model_pin);name(scope);name(context)
    require(core.digest()==expected_generation,'stale common experience generation')
    require(type(receipts)is tuple and 1<=len(receipts)<=8192,'bounded explicit dependencies')
    # Read a canonical independent copy from the existing authority. No
    # mutable derived pages or owner data are returned to this caller.
    _,body=core.views();seen=set();canonical=[]
    for receipt in receipts:
        require(type(receipt)is tuple and len(receipt)==5 and type(receipt[1])is int and all(type(receipt[i])is str for i in (0,2,3,4)),'exact typed source receipt')
        name(receipt[0]);name(receipt[2]);_digest(receipt[3]);_digest(receipt[4])
        require(receipt[0] not in seen,'duplicate source dependency')
        seen.add(receipt[0])
        entry=body._active.get(receipt[0])
        require(entry is not None and _receipt(entry[0])==receipt and body._atlas.current(body._owner,entry[0]),'stale dependent source')
        require(entry[1].scope==scope and entry[1].context==context,'wrong source scope or context')
        canonical.append(receipt)
    namespace=decode(body.dumps(),16<<20)['namespace']
    require(core.digest()==expected_generation,'experience changed during detached witness')
    # Stable across unrelated owner changes only after requalification.
    return sha256(encode(['pcd-experience-dependencies-v1',namespace,scope,context,model_pin,sorted(canonical)])).hexdigest()

def qualified_pack(core,delta,receipts,**qualification):
    pin=current_dependency_pin(core,receipts,**qualification)
    return pack(delta,pin)

def qualified_unpack(core,record,base,receipts,**qualification):
    pin=current_dependency_pin(core,receipts,**qualification)
    result=unpack(record,expected_base=base,expected_source_pin=pin)
    require(core.digest()==qualification['expected_generation'],'experience changed during detached decode')
    return result
