"""P82 source-only adapter for P73 lattice and existing P58/P64 transaction.

No new source identity, role, owner, or fact is inferred. Packet support IDs are
whole observed BPE tokens that overlap the literal, not a re-tokenized word.
"""
from dataclasses import dataclass
from sidecar import Sidecar,ScopeTicket,sha,jam
from registration import Session,Packet,req,tsha
from pending import Registrar
from pilot_scope import LiteralOccurrence


@dataclass(frozen=True)
class Binding:
    packet:Packet
    sidecar_pin:str
    interval:tuple
    literal_range_sha:str
    token_slices:tuple
    selected_sites:tuple
    support_left:bytes
    support_right:bytes
    exact_literal_token_slice:tuple|None
    source_stream_sha:str
    scope_epoch:int


@dataclass(frozen=True,eq=False)
class PendingBinding:
    binding:Binding
    pending:object


def proof(session,owner,receipt,side,ticket):
    req(type(session)is Session and type(receipt)is LiteralOccurrence and type(side)is Sidecar and type(ticket)is ScopeTicket,'typed source scope')
    # Check live disposable owner + independently enrolled exact occurrence
    # before any lexical preflight, then recheck after all view computations.
    session.scope.check(owner)
    registry=session.registry;epoch=registry.epoch
    req(registry.current(receipt),'independent current literal occurrence required')
    side.guard(ticket)
    req(side.scope==receipt.scope and ticket.scope==receipt.scope,'sidecar/occurrence scope mismatch')
    req(side.original is not None and side.original==receipt.raw and side.source_content_sha==receipt.raw_sha,'exact original raw source witness required')
    # P58 Tokenizer.prove reconstructs b' '+receipt.raw and offsets +1. Flat
    # trim loses original edges. Do not silently mint a different receipt.
    req(side.mode=='flat_prefix' and side.source_left==0 and side.source_right==len(receipt.raw)
        and side.presented==b' '+receipt.raw,'P58 incompatible native source transform / trimmed edges')
    # Registry.current only checks conflicting exact same spans. The minimal
    # one-literal P58/ReadLease source role must not let a caller select among
    # different/repeated current occurrences in same observed source scope.
    req(not any(o.occurrence_id!=receipt.occurrence_id and o.scope==receipt.scope and o.source_id==receipt.source_id
                and o.revision==receipt.revision and o.raw_sha==receipt.raw_sha and o.role==receipt.role
                and o.source_class==receipt.source_class and registry.current(o) for o in registry._occ.values()),
        'ambiguous multiple current literal occurrences')
    a,b=receipt.start+1,receipt.end+1
    view=side.by_range(a,b,'grapheme',ticket)
    req(view.original_range==(receipt.start,receipt.end) and view.raw==receipt.raw[receipt.start:receipt.end]
        and view.text==receipt.identity,'exact literal bytes and original interval')
    units=[u for u in side.units if u.start>=a and u.end<=b]
    req(bool(units) and units[0].start==a and units[-1].end==b and units[0].kind=='lexeme' and units[-1].kind=='lexeme'
        and all(u.kind in ('lexeme','space')for u in units),'partial or unsupported lexical phrase')
    sites=tuple(p.token_ordinal for p in view.token_slices);selected=tuple(side.ids[i]for i in sites)
    left=side.token_ends[sites[0]];right=side.token_ends[sites[-1]+1]
    over_left=side.presented[left:a];over_right=side.presented[b:right]
    req(all(c in b' \t\r\n'for c in over_left+over_right),'selected support crosses unrelated non-whitespace bytes')
    old_sites,old_ids=session.tokenizer.prove(receipt,side.ids)
    req(sites==old_sites and selected==old_ids,'P58 current tokenizer/site proof mismatch')
    p=Packet(receipt,side.ids,sites,selected,epoch)
    session._validate(owner,p)
    req(registry.epoch==epoch and registry.current(receipt),'source scope changed during preflight')
    return Binding(p,side.packet_pin,(a,b),sha(view.raw),view.token_slices,sites,over_left,over_right,view.token_ids,side.token_stream_sha,epoch)


class Bridge:
    """Use existing P64 private stage on disposable native component only."""
    def __init__(self,session):
        req(type(session)is Session,'existing P58 session');self.session=session;self.registrar=Registrar(session);self._binding=None
    def prepare(self,owner,receipt,side,ticket):return proof(self.session,owner,receipt,side,ticket)
    def validate(self,owner,binding,side,ticket):
        req(type(binding)is Binding,'typed lexical support proof')
        current=self.prepare(owner,binding.packet.receipt,side,ticket)
        req(current==binding,'stale/forged lexical support proof')
        return current.packet
    def begin(self,owner,binding,side,ticket):
        req(self._binding is None,'single pending lexical binding')
        p=self.validate(owner,binding,side,ticket)
        pending=self.registrar.begin(owner,p);out=PendingBinding(binding,pending);self._binding=out;return out
    def _check(self,owner,pending,side,ticket):
        req(type(pending)is PendingBinding and pending is self._binding,'exact pending lexical binding')
        self.validate(owner,pending.binding,side,ticket)
    def commit(self,owner,pending,side,ticket,*,authorize=False,inject_failure=False):
        self._check(owner,pending,side,ticket)
        try:
            entry=self.registrar.commit(owner,pending.pending,authorize=authorize,inject_failure=inject_failure)
        except BaseException:
            if self.registrar._pending is None:self._binding=None
            raise
        self._binding=None;return entry
    def cancel(self,owner,pending,side,ticket):
        self._check(owner,pending,side,ticket);self.registrar.cancel(owner,pending.pending);self._binding=None
    def discard_stale(self):
        # Private pending state only. No owner or registry writes.
        self.registrar.discard_stale();self._binding=None
