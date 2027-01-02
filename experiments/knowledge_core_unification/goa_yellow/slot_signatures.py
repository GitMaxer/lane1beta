"""Exact bounded query-local observed slot signatures.

Only actual verifier's closed current lookup cache may be captured. Empty
slots explicit, all object/source/row IDs preserved in actual canonical row
order; current generation/scope pinned separately. No global Map scan.
"""
from dataclasses import dataclass

@dataclass(frozen=True,order=True)
class SlotSignature:
    subject:str
    predicate:str
    rows:tuple[tuple[str,str,str],...]  # actual fact ID, object, source group

def slot_signature(key,group,charge):
    charge(1+len(group));out=[]
    for obj,receipts in group.items():
        charge(1+len(receipts));out.extend((r.id,obj,r.source) for r in receipts)
    charge(len(out)*(1+len(out).bit_length()));return SlotSignature(*key,tuple(sorted(out)))

def capture_slots(slots,charge):
    charge(len(slots)*(1+len(slots).bit_length()))
    return tuple(slot_signature(key,slots[key],charge) for key in sorted(slots))
