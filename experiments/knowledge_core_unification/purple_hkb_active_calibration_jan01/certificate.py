"""Acquisition-only exact source extension gate.
Old source facts must be unchanged throughout, including exterior. Only
declared independently authored additions are permitted; no overwritten,
removed, retyped or hidden competitor source can be treated as acquisition.
"""
from hashlib import sha256
from dataclasses import dataclass
from itertools import islice
from ..hkb.contract import require,encode,Observation
from ..hkb.body import _receipt
from ..purple_hkb_fast_tape_jan01.tape import leaves,sem,prov
from ..purple_hkb_fast_tape_jan01.law import TapeLaw
from .fixture import Address,Write
from ..purple_hkb_compact_issuance_jan01.accounting import heap

@dataclass(frozen=True,slots=True)
class Ticket:
    # Private in-process witness, never retained by new Law. Old immutable
    # state nodes share Entry/Pin/Evidence objects, not a second authority.
    owner:object
    law:object
    prior:object
    state:object
    journal_len:int
    addresses:tuple
    operations:tuple
    ids:tuple

def prepare(tape,old,prior,addresses,operations):
    require(type(old)is TapeLaw and old.current() and old.tape is tape and prior is tape.roots[0],
            "acquisition ticket must precede actual writes")
    addresses=tuple(addresses);operations=tuple(operations)
    expected={(a.tag+f"-event-{i}",("new-fit-author"if a.part=="fit"else"new-cal-author")+"-"+g):
              (a.part,f"{a.tag}-{i}",f"{a.tag}-{i+1}")for a in addresses for i in range(3)for g in ("red","blue")}
    rows=[Observation.parse(o.packet,tape.owner.parameters)for o in operations]
    require(len(rows)==len(expected) and {(r.event,r.group):(r.partition,r.left,r.right)for r in rows}==expected
            and all(type(o)is Write and o.expected_prior is None and r.revision==0 for o,r in zip(operations,rows,strict=True)),
            "unregistered acquisition write plan")
    state=tape.owner._atlas._state;ids=tuple(r.source for r in rows)
    require(len(set(ids))==len(ids)and all(i not in state.heads for i in ids),"acquisition source ID not new")
    return Ticket(tape.owner,old,prior,state,len(tape.owner._journal),addresses,operations,ids)

def validate_ticket(tape,old,prior,addresses,ticket):
    require(type(ticket)is Ticket and ticket.owner is tape.owner and ticket.law is old and ticket.prior is prior
            and ticket.addresses==tuple(addresses),"foreign/reordered acquisition ticket")
    a=ticket.state;b=tape.owner._atlas._state;ids=set(ticket.ids);ops=ticket.operations
    require(b.epoch==a.epoch+len(ops) and len(tape.owner._journal)==ticket.journal_len+len(ops)
            and len(b.sources)==len(a.sources)+len(ops) and len(b.heads)==len(a.heads)+len(ops),
            "acquisition source inventory cardinality changed")
    require(all(b.sources.get(k)is v for k,v in a.sources.items()) and all(b.heads.get(k)is v for k,v in a.heads.items()),
            "old exact source/head identity changed")
    require(set(b.sources)-set(a.sources)==ids and set(b.heads)-set(a.heads)==ids,
            "hidden/unregistered acquisition source")
    require(all(tape.owner._journal[ticket.journal_len+i]==("write",o.packet) for i,o in enumerate(ops)),
            "acquisition journal mismatch")
    require(len(b.history)==len(a.history)+len(ops) and all(x is y for x,y in zip(a.history,islice(b.history,len(a.history)),strict=True)),
            "old immutable source history changed")
    for e,sid,o in zip(islice(b.history,len(a.history),None),ticket.ids,ops,strict=True):
        require(e is b.sources[sid] and e is b.heads[sid] and e.record.raw==o.packet,"unplanned new source receipt")
    seen=set();heap(tape,seen);extra=heap(ticket,seen)
    require(extra<=2_000_000,"acquisition temporary source ticket cap")
    return extra

def certify(tape,old,prior_root,addresses,ticket):
    require(type(old)is TapeLaw and old.tape is tape and old.intact()and tape.current() and sem(prior_root)==old.semantic and prov(prior_root)==old.provenance,
            "foreign/forged old acquisition capability")
    ticket_heap=validate_ticket(tape,old,prior_root,addresses,ticket)
    previous={v.cell:v for v in leaves(prior_root)}
    current={v.cell:v for v in leaves(tape.roots[0])}
    expected={a.cell:a for a in addresses}
    require(len(expected)==len(addresses)and all(type(a)is Address for a in addresses),"invalid acquisition plan")
    require(set(previous).isdisjoint(expected)and set(current)==set(previous)|set(expected),"unexpected/missing acquisition cell")
    require(all(previous[c]==current[c]for c in previous),"old source proof changed during acquisition")
    oldevents={i for c in previous.values()for i in c.events}
    oldentities={v for eid in oldevents for v in (tape._events[eid].row.left,tape._events[eid].row.right)}
    oldgroups={g for c in previous.values()for g in c.groups}
    newentities=set();newgroups={};receipts=[];observed=[]
    for cell,a in sorted(expected.items()):
        chain=current[cell]
        require(chain.part==a.part and not set(chain.events)&oldevents,"old chain reused/retyped")
        actual=set()
        prefix="new-fit-author"if a.part=="fit"else"new-cal-author"
        groups={prefix+"-red",prefix+"-blue"}
        require(set(chain.groups)==groups and not groups&oldgroups,"new author group not independent")
        for i,event in enumerate(chain.events):
            stamp=tape._events[event];r=stamp.row
            require(r.event==a.tag+f"-event-{i}" and r.partition==a.part and set(stamp.groups)==groups,"source event author mismatch")
            require((r.left,r.right)==(f"{a.tag}-{i}",f"{a.tag}-{i+1}"),"new entity mismatch")
            actual.update((r.left,r.right));receipts.extend(_receipt(p)for p in stamp.pins)
        require(not actual&oldentities and not actual&newentities and len(actual)==4,"entity partition overlap")
        newentities|=actual
        for g in groups:require(newgroups.setdefault(g,a.part)==a.part,"author group partition overlap")
        observed.append((cell,a.part,chain.receipt_proof.hex()))
    require(len(receipts)==len(expected)*6 and len(set(receipts))==len(receipts),"source receipt cardinality")
    d=sha256(encode([old.provenance.hex(),tape.roots_for(8)[1].hex(),sorted(observed),sorted(receipts)])).hexdigest()
    return dict(digest=d,unchanged=len(previous),old_chain_identity=sum(previous[c]is current[c]for c in previous),added=len(expected),
                added_receipts=len(receipts),new_entities=len(newentities),new_groups=sorted(newgroups.items()),ticket_extra_heap=ticket_heap)
