"""M255: explicit one-generation batch requalification of process-owned
DerivedExperienceField and GroupedDerivedField models. One independent copy of existing HKB per
batch. All dependent packets must still have exactly their original active
receipt. No refit on unchanged witnesses; invalid entries are None, never
served. Old cache stays stale. No concurrent or hostile process guarantee.
"""
from ..global_merge.experience_core import ExperienceCore
from ..hkb.body import _receipt
from ..hkb.contract import require
from .derived_experience_field import DerivedExperienceField
from .grouped_derived_field import GroupedDerivedField

def refresh_fields(core,fields,*,expected_generation):
    require(type(core)is ExperienceCore and type(expected_generation)is str and core.digest()==expected_generation,'current authority required')
    require(type(fields)is tuple and 1<=len(fields)<=256 and len({id(f) for f in fields})==len(fields),'bounded distinct fields')
    require(all(type(f) in (DerivedExperienceField,GroupedDerivedField) and f._core is core and f._snapshot is not None and f._W is not None for f in fields),'process-owned live fields only')
    snapshot=core.snapshot();_,body=core.views();tested={};results=[]
    for f in fields:
        valid=True
        for receipt in f._receipts:
            key=(receipt,f._scope)
            if key not in tested:
                active=body._active.get(receipt[0]);tested[key]=bool(active is not None and _receipt(active[0])==receipt and body._atlas.current(body._owner,active[0]) and (active[1].scope,active[1].context,active[1].predicate)==f._scope)
            if not tested[key]:valid=False;break
        if not valid:results.append(None);continue
        # All original byte-bound training and CAL witnesses still current.
        # Reuse immutable derived weights, never a caller-supplied matrix.
        new=object.__new__(type(f));new.__dict__.update(f.__dict__);new._snapshot=snapshot;new._generation=expected_generation;results.append(new)
    require(core.snapshot() is snapshot and core.digest()==expected_generation,'publication during batch qualification')
    return tuple(results)
