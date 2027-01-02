"""Bounded all-or-refuse preflight for an ordered sequence of stock leases.

Each witnessed fact/source receipt must have its own full canonical role
triplet already bound by the local owner. This is a sequence of *existing*
CoordinateLease/Activation descriptors, not a native scheduler, geometry
operator, source acquisition, promise of future delivery, or executable
proof. Future receiver code must revalidate current authority and actual
per-hop events; a tuple's order is not physical chronology.
"""
from dataclasses import dataclass

from .goa_native import (GeometryResult, Readout, Request, FactPin, VERIFIED,
                         MAX_STEPS, MAX_LANES)
from .proofs import ReasonResult, MAX_DEPTH
from .stock_role_transport import StockRoleMatch

# One stock lease must provide all three canonical role lanes. Never widen
# the existing GOA geometry payload budget to fit more proof receipts.
MAX_LEASES = min(MAX_STEPS, MAX_LANES // 3)


@dataclass(frozen=True, slots=True)
class LeaseInput:
    """Owner-supplied native descriptors; indices are zero-based proof order."""
    hop: int
    receipt: int
    fact_id: str
    lease: object
    activation: object


@dataclass(frozen=True, slots=True)
class SequenceStep:
    hop: int
    receipt: int
    fact: FactPin
    stock: StockRoleMatch

    @property
    def execution_permitted(self):
        return False


@dataclass(frozen=True, slots=True)
class StockSequence:
    request: Request
    seal: str
    steps: tuple[SequenceStep, ...]
    hops: int
    bank_revision: int
    context_epoch: int

    @property
    def lane_count(self):
        return sum(len(step.stock.routes) for step in self.steps)

    @property
    def stock_plan_calls(self):
        return len(self.steps)

    @property
    def execution_permitted(self):
        return False


def _ordered_facts(request: Request, result: ReasonResult):
    """Replay the witness's grouping; never reconstruct hops by similarity."""
    if (type(result) is not ReasonResult or result.status != request.status or
        result.status not in VERIFIED or result.execution_permitted is not False or
        result.complete is not True or result.unresolved or result.conflicts or
        len(result.witnesses) != 1):
        raise ValueError("one complete verified ordered witness required")
    witness, = result.witnesses
    if not 1 <= len(witness.hops) <= MAX_DEPTH or len(witness.guards) > 1:
        raise ValueError("bounded proof hop sequence required")
    snap=request.snapshot
    if (result.owner,result.generation,result.context,result.scope_version) != (
        snap.owner,snap.generation,snap.context,snap.scope_version
    ):
        raise ValueError("foreign proof owner/generation")
    if (sum(len(h.receipts) for h in witness.hops)>MAX_LEASES or
        sum(len(h.receipts) for h in witness.guards)>MAX_STEPS):
        raise ValueError("stock sequence receipt cap")
    if result.certificate!=request.proof_key:
        raise ValueError("sequence witness does not match live graph proof pin")
    out=[];flat_index=0
    for hi,hop in enumerate(witness.hops):
        if not hop.receipts:
            raise ValueError("unwitnessed path hop")
        for ri,receipt in enumerate(hop.receipts):
            if flat_index>=len(request.support):
                raise ValueError("missing ordered fact receipt")
            fact=request.support[flat_index];flat_index+=1
            if (fact.id,fact.subject,fact.predicate,fact.object,fact.source,
                fact.version,fact.scope_version) != (receipt.id,hop.subject,hop.predicate,
                hop.object,receipt.source,receipt.version,receipt.scope_version):
                raise ValueError("graph proof receipt misbound to ordered fact")
            out.append((hi,ri,fact))
    if flat_index!=len(request.support):
        raise ValueError("extra support outside ordered proof path")
    guard_pins=[]
    for hop in witness.guards:
        for receipt in hop.receipts:
            guard_pins.append((receipt.id,hop.subject,hop.predicate,hop.object,
                               receipt.source,receipt.version,receipt.scope_version))
    if tuple(guard_pins)!=tuple((f.id,f.subject,f.predicate,f.object,f.source,
                                f.version,f.scope_version) for f in request.guards):
        raise ValueError("guard proof receipt mismatch")
    return tuple(out),len(witness.hops)


def match_stock_sequence(adapter: Readout, ticket: GeometryResult, *,
                         result: ReasonResult, inputs: tuple[LeaseInput, ...],
                         owner, bank, view, qualify_owner, max_leases=MAX_LEASES):
    """All-or-refuse stock preflight, one full role lease per fact receipt.

    Corroboration is preserved *within* its original logical hop, never
    represented as a new inference step. This intentionally refuses shared
    physical lanes, missing/extra roles, and partial plans. The same owner,
    bank revision and coordinate context epoch are required for all steps.
    Caller must supply a real local graph/native identity join. No physical
    execution or scheduler command is returned, even on complete parity.
    """
    from ziwago.memory.native_knowledge_coordinates import plan_role_read
    if type(adapter) is not Readout or type(ticket) is not GeometryResult:
        raise ValueError("live graph geometry lease required")
    # Failed preflight disposes the outstanding ticket; no partially admitted
    # plan or reusable payload remains even if failure predates consume.
    try:
        if type(max_leases) is not int or not 1<=max_leases<=MAX_LEASES:
            raise ValueError("bounded stock sequence lease budget required")
        expected,nhops=_ordered_facts(ticket.request,result)
        if (type(inputs) is not tuple or len(inputs)!=len(expected) or
                not 1<=len(inputs)<=max_leases or
                any(type(x) is not LeaseInput for x in inputs)):
            raise ValueError("exact bounded sequence input count required")
        for x,(hi,ri,fact) in zip(inputs,expected):
            if type(x.hop) is not int or type(x.receipt) is not int or type(x.fact_id) is not str or (
                    x.hop,x.receipt,x.fact_id)!=(hi,ri,fact.id):
                raise ValueError("missing/duplicate/permuted proof step")
        snap=ticket.request.snapshot
        if qualify_owner is None or qualify_owner(snap,owner,bank) is not True:
            raise ValueError("missing current graph/native owner association")
        plan=adapter.consume_native(ticket)
        if len(plan.entries)!=3*len(expected):
            raise ValueError("one complete canonical triplet per ordered fact required")
        steps=[];used_lineages=set();revision=bank.revision;epoch=None
        gain=tuple(bank.gain(z) for z in range(bank.zones));min_energy=bank.min_energy
        def guard():
            if (bank.revision!=revision or qualify_owner(snap,owner,bank) is not True or
                    bank.min_energy!=min_energy or
                    tuple(bank.gain(z) for z in range(bank.zones))!=gain):
                raise ValueError("owner or bank changed during sequence preflight")
        # All stock planning is detached. Nothing is returned until every
        # exact proof/source/role binding and owner check has passed.
        for index,(item,(hi,ri,fact)) in enumerate(zip(inputs,expected)):
            entries=plan.entries[3*index:3*index+3]
            if tuple(e.pin.kind for e in entries)!=("object","relation","context") or any(
                e.pin.fact!=fact for e in entries):
                raise ValueError("missing/permuted role or foreign fact in triplet")
            h=view.validate(item.lease,owner=owner,bank=bank)
            stock=plan_role_read(view,item.lease,item.activation)
            if (stock.lineage in used_lineages or stock.bank_revision!=revision or
                    (epoch is not None and stock.context_epoch!=epoch) or
                    stock.deferred or len(stock.routes)!=3 or stock.operator_calls!=0):
                raise ValueError("duplicate/stale/incomplete stock role sequence")
            used_lineages.add(stock.lineage);epoch=stock.context_epoch
            for entry,route in zip(entries,stock.routes):
                pin,lane,address=entry.pin,route.lane,route.address
                if (pin.page_key,pin.page_revision,pin.page_sha,pin.page_event,
                    pin.zone,pin.kind,pin.tile,pin.weight,pin.values64) != (
                        address.key,address.revision,address.page_sha,address.event,
                        route.zone,address.role,lane.index,lane.weight,
                        lane.values.astype('<f4',copy=False).tobytes()):
                    raise ValueError("exact ordered stock route differs from fact geometry")
                if (lane.record,lane.kind,entry.lane.record,entry.lane.kind)!=(
                    address.key,address.role,address.key,address.role):
                    raise ValueError("native role/address identity mismatch")
            guard()
            # This per-receipt plan is only a detached match. Same full proof
            # pin as parent; the explicit fact/ordinal says it is not the
            # complete path or a chronological delivery witness.
            partial=StockRoleMatch(plan.request,plan.seal,stock.lineage,revision,
                stock.context_epoch,h.fingerprint,tuple(e.pin for e in entries),
                item.activation.zones,item.activation.weights,item.activation.energy,
                gain,min_energy,stock.interaction_indices)
            steps.append(SequenceStep(hi,ri,fact,partial))
        # Revalidate every lease again at end; an earlier step cannot stay
        # admitted if the last step changed bank/context or source scope.
        for item,step in zip(inputs,steps):
            if view.validate(item.lease,owner=owner,bank=bank).fingerprint!=step.stock.source:
                raise ValueError("coordinate source changed during sequence preflight")
        guard()
        return StockSequence(plan.request,plan.seal,tuple(steps),nhops,revision,epoch)
    except BaseException:
        adapter.close()
        raise
