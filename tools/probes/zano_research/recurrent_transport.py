"""Wave 31: capacity-aware recurrent transport (isolated FP64 shadow).

Native Mesh's silent recurrence is retention*(.85*x + .15*W^T*x).
This candidate separates recurrent mobility from decay, conserves the
post-decay activity budget and rejects crowded transfers back to their
source. No generator, learning, topology or native state writes.
Activity mass here is an L1 numerical invariant, NOT metabolic ATP.
"""
from dataclasses import dataclass
import math

ROW_TOL = 1e-6
CAP = 2.0


@dataclass(frozen=True)
class ContactFlux:
    # Physical sparse slot, not deduplicated source/destination pair.
    source: int
    slot: int
    target: int
    offered: float
    delivered: float
    returned: float


@dataclass(frozen=True)
class TransportReceipt:
    activity: tuple
    offered: float
    delivered: float
    returned: float
    held_dead_row: float
    expected_mass: float
    mass_error: float
    contacts: tuple[ContactFlux,...] = ()


def _validate(activity, targets, weights, retention, mobility):
    x = tuple(float(v) for v in activity)
    n = len(x)
    t = tuple(tuple(row) for row in targets)
    w = tuple(tuple(float(v) for v in row) for row in weights)
    if not n or len(t) != n or len(w) != n:
        raise ValueError("population geometry")
    if not math.isfinite(retention) or not .35 <= retention <= .92:
        raise ValueError("native retention range")
    if not math.isfinite(mobility) or not 0 <= mobility <= 1:
        raise ValueError("mobility")
    if any(not math.isfinite(v) or not 0 <= v <= CAP for v in x):
        raise ValueError("activity")
    k = len(t[0])
    if not k or any(len(tr) != k or len(wr) != k for tr, wr in zip(t, w)):
        raise ValueError("contact geometry")
    for tr, wr in zip(t, w):
        if any(type(j) is not int or not 0 <= j < n for j in tr):
            raise ValueError("target")
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in wr):
            raise ValueError("weight")
        total = math.fsum(wr)
        if total != 0 and abs(total-1) > ROW_TOL:
            raise ValueError("non-normalized row")
    return x, t, w


def native_control(activity, targets, weights, retention=.70, mobility=.15):
    """Native silent formula in FP64, no writes. Adjustable mobility is a sham arm."""
    x, t, w = _validate(activity, targets, weights, retention, mobility)
    fields = [[] for _ in x]
    for v, tr, wr in zip(x, t, w):
        for j, a in zip(tr, wr):
            fields[j].append(v*a)
    raw = tuple(retention*((1-mobility)*v + mobility*math.fsum(f))
                for v, f in zip(x, fields))
    return tuple(min(CAP, v) for v in raw)


def capacity_transport(activity, targets, weights, retention=.70, mobility=.15,*,capture_contacts=False):
    """Bounded directed flow; accepted flux debited at source exactly once.

    Start with r*x. Offer at most mobility*r*x per normalized source row.
    Scale all non-self offers to a destination by the same headroom ratio.
    Headroom uses the PRE-transfer r*x, hence incoming transfers cannot
    exceed its capacity even when rejected outgoing flux remains upstream.
    Self contacts simply hold their share. Empty rows deliberately retain
    their stranded share; this differs from native silent decay on dead rows.
    No order-dependent winner, topology replacement, or new chemical pool.
    Optional contact receipts record non-self offers separately by native slot;
    inactive/self contacts provide no transport, and are not credited. This
    ledger is pre-competition numerical mass, not energy or plasticity.
    """
    if type(capture_contacts) is not bool:
        raise ValueError("contact capture flag")
    x, t, w = _validate(activity, targets, weights, retention, mobility)
    held = tuple(retention*v for v in x)
    offers = []
    inbox = [[] for _ in x]
    dead = []
    for i, (v, tr, wr) in enumerate(zip(held, t, w)):
        total = math.fsum(wr)
        if not total:
            dead.append(mobility*v)
            continue
        for slot,(j,a) in enumerate(zip(tr,wr)):
            if j != i and a:
                f = mobility*v*(a/total)
                offers.append((i,slot,j,f))
                inbox[j].append(f)
    demand = tuple(math.fsum(f) for f in inbox)
    scale = tuple(min(1., (CAP-v)/d) if d else 1.
                  for v,d in zip(held,demand))
    sent = [[] for _ in x]
    received = [[] for _ in x]
    delivered = []
    contacts=[]
    for i,slot,j,f in offers:
        accepted = f*scale[j]
        sent[i].append(accepted)
        received[j].append(accepted)
        delivered.append(accepted)
        if capture_contacts:
            contacts.append(ContactFlux(i,slot,j,f,accepted,f-accepted))
    result = tuple(math.fsum((v,-math.fsum(s),math.fsum(a)))
                   for v,s,a in zip(held,sent,received))
    # Permit roundoff only, not a physical clamp or unexplained mass repair.
    if any(not math.isfinite(v) or v < -1e-13 or v > CAP+1e-13 for v in result):
        raise ArithmeticError("capacity invariant")
    result = tuple(max(0.,min(CAP,v)) for v in result)
    mass = math.fsum(held)
    error = math.fsum(result)-mass
    if abs(error) > 1e-12*max(1.,mass):
        raise ArithmeticError("mass invariant")
    offered = math.fsum(f for _,_,_,f in offers)
    accepted = math.fsum(delivered)
    return TransportReceipt(result,offered,accepted,offered-accepted,
                            math.fsum(dead),mass,error,tuple(contacts))


def chemical_mobility(ach, ne, *, enabled=False, ne_reference=.3):
    """Experimental bounded transport-only control, not a biological fit.

    Tonic ACh=.5 and NE=.3 reproduce .15. High NE/ACh can increase
    mobility; low levels preserve spatial localization. Retention remains
    the existing owner's separate choice; no ATP debit is inferred here.
    """
    if (type(enabled) is not bool or not math.isfinite(ach) or not 0<=ach<=2
            or not math.isfinite(ne) or ne<0
            or not math.isfinite(ne_reference) or ne_reference<=0):
        raise ValueError("chemical inputs")
    if not enabled:
        return .15
    # Stable occupancy, avoiding overflow in ne+reference.
    occ = 0. if ne == 0 else (1/(1+ne_reference/ne) if ne>=ne_reference
                              else (ne/ne_reference)/(1+ne/ne_reference))
    a = (ach-.5)/1.5 if ach>=.5 else (ach-.5)/.5
    return max(.05,min(.50,.15+.20*(2*occ-1)+.15*a))
