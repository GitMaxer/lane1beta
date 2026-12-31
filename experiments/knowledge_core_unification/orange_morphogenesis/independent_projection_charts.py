"""M382 explicit independently FIT-sourced learned semantic charts.
A withdrawn learned chart is unavailable; surviving independently sourced
charts stay readable without pretending partial geometry equals full geometry.
No dynamic routing to output tokens, no source provenance authentication.
"""
from contextlib import ExitStack,contextmanager
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from .observed_projection_basis import ObservedProjectionBasis,ProjectionQualifiedContext
from .corpus_context_bank import ContextBank
from .knowledge_numeric_primitives import digest_array,frozen
from .packed_context_projection import projection_digest
@dataclass(frozen=True)
class ChartComponent:
    name:str
    basis_pin:str
    bank_pin:str
    receipt:object
    field:object
    state:str
@dataclass(frozen=True)
class ChartObservation:
    owner_pin:str
    components:tuple
    full:object
class IndependentProjectionCharts:
    def __init__(self,charts):
        rows=tuple(charts)
        if not rows or len(rows)>64 or any(type(x)is not tuple or len(x)!=3 or type(x[0])is not str or not x[0]or type(x[1])is not ObservedProjectionBasis or type(x[2])is not ContextBank for x in rows):raise ValueError('identified learned charts')
        self._charts=tuple(sorted(rows,key=lambda x:x[0]))
        if len(set(x[0]for x in rows))!=len(rows)or len(set(id(x[1])for x in rows))!=len(rows)or len(set(id(x[2])for x in rows))!=len(rows):raise ValueError('distinct chart owners')
        with self._locked():
            self._validate();self._validated_pin=self._pin();self._leases={}
    @contextmanager
    def _locked(self):
        with ExitStack()as stack:
            for basis in sorted((x[1]for x in self._charts),key=id):stack.enter_context(basis._lock)
            for bank in sorted((x[2]for x in self._charts),key=id):stack.enter_context(bank._lock)
            yield
    def _validate(self):
        geometry=None;fit=set();used=set();fit_content=set();used_content=set()
        for name,basis,bank in self._charts:
            row=(digest_array(bank._keys),digest_array(bank._prior))
            if geometry is None:geometry=row
            if row!=geometry or projection_digest(bank._projection)!=projection_digest(basis._matrix)or row[1]!=basis._prior_pin:raise ValueError('chart coordinate or geometry mismatch')
            ids=set(basis._sources)
            if ids&fit:raise ValueError('shared learned FIT identity')
            fit|=ids;used|=set(bank._support)|set(bank._fit)
            # Source identities alone miss byte-identical renamed documents.
            # For fresh bases, source content receipt exists; legacy cold v1
            # restore deliberately does not pretend to have this extra proof.
            if hasattr(basis,'_source_content'):
                cp=set(basis._source_content.values())
                if cp&fit_content:raise ValueError('shared learned FIT token content')
                fit_content|=cp
            used_content.update(bank._content_pins.values())
        if fit_content&used_content:raise ValueError('learned FIT and support/reference token content overlap')
        if fit&used:raise ValueError('learned FIT and support/reference overlap')
    def _pin(self):
        return sha256(repr(tuple((name,basis.pin(),bank.pin())for name,basis,bank in self._charts)).encode()).hexdigest()
    def pin(self):
        with self._locked():return self._pin()
    def read(self,cue,*,expected_pin):
        with self._locked():
            if expected_pin!=self._pin():return None
            if expected_pin!=self._validated_pin:
                self._validate();self._validated_pin=expected_pin;self._leases={}
            out=[]
            for name,basis,bank in self._charts:
                bp,mp=basis.pin(),bank.pin()
                if not basis.current(bp):
                    out.append(ChartComponent(name,bp,mp,None,None,'fit-withdrawn'));continue
                l=self._leases.get(name)
                if l is None:
                    l=ProjectionQualifiedContext(basis,bank,expected_basis=bp,expected_bank=mp);self._leases[name]=l
                x=l.read(cue,expected_basis=bp,expected_bank=mp)
                out.append(ChartComponent(name,bp,mp,None if x is None else x[0],None if x is None else x[1],'unqualified'if x is None else 'qualified'))
            # A full joined read requires identical route and support proof.
            complete=all(x.state=='qualified'for x in out)
            if complete:
                witness={(x.receipt.row,x.receipt.cue_pin,x.receipt.sources)for x in out}
                complete=len(witness)==1
            full=frozen(np.concatenate([x.field for x in out]))if complete else None
            return ChartObservation(expected_pin,tuple(out),full)
