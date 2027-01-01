"""Actual TapeGate issued capability boundary. Detached in-process only.

A source stamp is not a signature or external serialization credential.
Cold bootstrap independently reconstructs actual owner receipt inventory.
Every subsequent stamp is issued only after a successful original audited
TapeGate transaction. Direct base bypass, equal-content root clones,
forged stamp or foreign owner fail closed. No mutable stamp cache.
"""
from dataclasses import dataclass
from time import perf_counter
from collections.abc import MutableMapping
from ..hkb.contract import require
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape

MAPS=("_events","_prefixes","_needs","_entities","_groups","_chains","_cells")
def _factory():
    class TapeMap(MutableMapping):
        # Distinct mapping wrapper, not dict subclass: normal mutation API
        # and dict.__setitem__ cannot bypass transaction authorization.
        # Transfer original backing dictionary, no duplicate numeric facts.
        __slots__=("__data","__issuer")
        def __init__(self,data,issuer):self.__data=data;self.__issuer=issuer
        def __getitem__(self,k):return self.__data[k]
        def __iter__(self):return iter(self.__data)
        def __len__(self):return len(self.__data)
        def __setitem__(self,k,v):
            require(self.__issuer._allowed(),"unissued Tape map mutation");self.__data[k]=v
        def __delitem__(self,k):
            require(self.__issuer._allowed(),"unissued Tape map mutation");del self.__data[k]
    # Lexical source backing access only. No raw dict in public Stamp.
    def backing(m):return m._TapeMap__data
    def map_issuer(m):return m._TapeMap__issuer
    @dataclass(frozen=True,slots=True,weakref_slot=True)
    class Stamp:
        issuer:object
        tape:object
        owner:object
        guard:object
        roots:tuple
        versions:tuple
        state:object
        delta:object
        maps:tuple
        ticket:object
    def seal(issuer):
        t=issuer.tape
        ticket=object()
        s=Stamp(issuer,t,t.owner,t.guard,t.roots,t.versions,t.state,t.delta,tuple(getattr(t,k)for k in MAPS),ticket)
        t.token=s;issuer._Issuer__issued=s;issuer._Issuer__ticket=ticket
    class Issuer:
        __slots__=("_base","__issued","__writing","__backings","__ticket")
        def __init__(self,base):
            require(type(base)is TapeGate and base.plan is None and base.tape.current()and base.tape.owner is base.owner and base.tape.guard is base.guard,
                    "actual independent TapeGate required")
            t=base.tape
            require(type(t.token)is object and not hasattr(t,"_fast_authority"),"already issued or externally resealed source")
            # Full independent source inventory and cold Tape reconstruction.
            exact_tape(t,True)
            self._base=base;self.__writing=False;t._fast_authority=self
            self.__backings=tuple(getattr(t,k)for k in MAPS)
            for k in MAPS:
                d=getattr(t,k);require(type(d)is dict,"actual original Tape map");setattr(t,k,TapeMap(d,self))
            seal(self)
        def __copy__(self):raise TypeError("issued source authority cannot be copied")
        def __deepcopy__(self,memo):raise TypeError("issued source authority cannot be copied")
        def __reduce_ex__(self,protocol):raise TypeError("issued source authority cannot be serialized")
        @property
        def tape(self):return self._base.tape
        @property
        def owner(self):return self._base.owner
        @property
        def guard(self):return self._base.guard
        @property
        def incidence(self):return self._base.incidence
        @property
        def _groups(self):return self.tape._groups
        @property
        def _entities(self):return self.tape._entities
        def roots_for(self,feature):return self.tape.roots_for(feature)
        def _allowed(self):return self.__writing
        def current(self):
            try:
                t=self.tape;s=self.__issued
                return bool(not self.__writing and type(self._base)is TapeGate and type(s)is Stamp and s.issuer is self and s.tape is t and self._base.owner is t.owner and self._base.guard is t.guard and t._fast_authority is self and t.token is s
                    and type(self.__ticket)is object and s.ticket is self.__ticket
                    and t.owner is s.owner and t.guard is s.guard and t.roots is s.roots and t.versions is s.versions
                    and t.state is s.state and t.delta is s.delta and t.current()
                    and all(getattr(t,k)is m and type(m)is TapeMap and map_issuer(m)is self and backing(m)is d for k,m,d in zip(MAPS,s.maps,self.__backings,strict=True)))
            except (TypeError,AttributeError):return False
        def ticket(self):
            # Exact lightweight generation capability has no owner/root refs.
            # Only the current private Stamp can authorize returning it.
            require(self.current(),"no current private generation ticket")
            return self.__ticket
        def transact(self,operations):
            require(self.current(),"unissued/stale source capability")
            old=self.__issued;old_ticket=self.__ticket
            self.__writing=True
            try:r=self._base.transact(operations)
            except Exception:
                self.__writing=False
                # TapeGate restores exact old token/state/roots on rollback.
                require(self.current()and self.__issued is old and self.__ticket is old_ticket,"source rollback no longer issued")
                raise
            self.__writing=False
            require(self.tape.current()and type(self.tape.token)is object,"source transaction did not issue actual state")
            seal(self)
            return r
        def backing_heap(self,seen):
            # Private slots must be metered explicitly: heap() intentionally
            # doesn't traverse name-mangled backing attributes. Count
            # original dicts with same shared-object seen set; no raw map
            # references exposed to model callers.
            from ..purple_hkb_compact_issuance_jan01.accounting import heap
            return heap(self.__backings,seen)
        def audit(self):
            require(self.current(),"unissued source audit")
            return exact_tape(self.tape,True)
    return Issuer,Stamp
Issuer,Stamp=_factory()

def issued(tape):
    a=getattr(tape,"_fast_authority",None)
    require(type(a)is Issuer and a.tape is tape and a.current(),"no current independently issued source authority")
    return a
