"""Explicit N48 opt-in numeric advisory reissue in the N46 observer.

No incoming native metadata retained or reused. The actual live receiver is
independently inspected by the same N46 implementation after every fresh
source-qualified advisory reissue. No new native source, scheduling or dose.
"""
from dataclasses import dataclass,field
from ..goa_orange_integration.prepared_geometry_advisory import issue_prepared_geometry_advisory,AdvisoryReuseStats
from .observer import _observer_request,_finish_current_observer,ObserverPreflight


@dataclass(frozen=True)
class PreparedObserverInspection:
    inspection:ObserverPreflight
    reuse:AdvisoryReuseStats
    execution_permitted:bool=field(default=False,init=False)


def inspect_prepared_current_observer(body,*,namespace,plans,wire,receiver,prepared,max_reads=4096):
    owner,epoch=_observer_request(body,wire,receiver)
    current=issue_prepared_geometry_advisory(body,namespace=namespace,plans=plans,prepared=prepared,max_reads=max_reads)
    result=_finish_current_observer(body,wire,receiver,owner,epoch,current.advisory)
    return PreparedObserverInspection(result,current.reuse)
