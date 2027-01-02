"""N32: component-only observed clock lifecycle fence, not physical time authority.

Only operations mediated by this caller-local fixture scope advance its
observed epoch. Unsupervised exact-state ABA is unobservable by design;
no epoch is inferred from owner identity, wall time or numeric counters.
"""
from dataclasses import dataclass,field
from types import SimpleNamespace
import math,weakref
from ziwago.memory.dual_hippocampus import ThetaClock
from ziwago.memory.native_knowledge_core import Activation
from ..goa_orange_native_prepared_compatibility.adapter import PreparedNativeCompatibility,CompatibilitySelection
from ..goa_orange_reading.reading import _activation_pin


class ClockFixtureOwner:
    """Standalone stock clock and stock component bank, no organism tick."""
    def __init__(self,zones,*,mode='token',cycle_steps=8):
        self.moe_cortex=SimpleNamespace(n_columns=zones,columns=[])
        self.theta=ThetaClock(mode=mode,cycle_steps=cycle_steps)


def _capture(c):
    if type(c)is not ThetaClock:raise ValueError('exact standalone ThetaClock required')
    z=(c.mode,c.cycle_steps,c.freq_hz,c.dt,c.t,c._token_index,c._last_phase_sign,c._retrieved_in_cycle)
    if z[0]not in('token','fast','baseline')or not all(math.isfinite(x)for x in(z[1],z[2],z[3],z[4],z[6]))or min(z[1:4])<=0 or z[4]<0 or type(z[5])is not int or z[5]<0 or type(z[7])is not bool:raise ValueError('finite stock component clock state')
    return z


@dataclass(frozen=True,eq=False)
class ClockDiagnosticLease:
    selection_pin:str
    selection_lineage:str
    bank_revision:int
    context_epoch:int
    activation_pin:str
    role_page_event_labels:tuple
    observed_component_epoch:int
    component_step_label:int
    component_clock_state:tuple
    max_component_steps:int
    continuity_scope:str='only_observed_fixture_lifecycle'
    physical_clock_incarnation:str|None=field(default=None,init=False)
    source_authenticated:bool=field(default=False,init=False)
    physical_time_qualified:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


@dataclass(frozen=True)
class ClockQualification:
    status:str
    component_current:bool=False
    physical_clock_incarnation:str|None=field(default=None,init=False)
    physical_time_qualified:bool=field(default=False,init=False)
    source_authenticated:bool=field(default=False,init=False)
    execution_permitted:bool=field(default=False,init=False)


class ObservedClockScope:
    """Fixture-only observed reset/configure/step lifecycle + independent N23 cut.

    Never hook or change actual organism, native clock class, receiver or
    activation. A `component_current` result is a diagnostic under the
    cooperative mediated-lifecycle assumption; hidden exact-state ABA is
    explicitly undetectable. No physical time can be qualified here.
    """
    def __init__(self,coordinator,adapter):
        if type(coordinator)is not PreparedNativeCompatibility or type(adapter.owner)is not ClockFixtureOwner:raise ValueError('exact N23 fixture clock scope required')
        coordinator._guard(adapter)
        self._c=coordinator;self._adapter=adapter;self._owner=adapter.owner;self._clock=self._owner.theta
        self._last=_capture(self._clock);self._epoch=0;self._steps=0;self._stale=False;self._issued=weakref.WeakKeyDictionary()

    def _guard(self,adapter):
        if adapter is not self._adapter:raise ValueError('foreign clock component owner')
        if self._stale:raise ValueError('permanently stale observed clock scope')
        try:
            self._c._guard(adapter)
            if adapter.owner is not self._owner or self._owner.theta is not self._clock or _capture(self._clock)!=self._last:
                raise ValueError('unobserved component clock change')
        except (ValueError,RuntimeError):self._stale=True;raise

    def _operate(self,adapter,fn,*,incarnation=False,step=False):
        self._guard(adapter)
        try:fn()
        except BaseException:
            self._guard(adapter);raise
        self._last=_capture(self._clock)
        self._c._guard(adapter)
        if incarnation:self._epoch+=1
        if step:self._steps+=1

    def step(self,adapter,*,token_event):
        if type(token_event)is not bool:raise ValueError('explicit component token event required')
        self._operate(adapter,lambda:self._clock.step(token_event=token_event),step=True)

    def mark_retrieved(self,adapter):self._operate(adapter,self._clock.mark_retrieved)
    def reset(self,adapter):self._operate(adapter,self._clock.reset_state,incarnation=True)
    def configure(self,adapter,mode,cycle_steps):self._operate(adapter,lambda:self._clock.configure(mode,cycle_steps),incarnation=True)

    def _source(self,adapter,compat,activation):
        if (type(compat)is not CompatibilitySelection or compat not in self._c._issued or compat.selection.status!='candidate_only'
                or compat.selection.prepared is None or type(activation)is not Activation or _activation_pin(activation)!=compat.activation_pin):raise ValueError('exact current issued source-qualified component selection and activation required')
        self._c.reader.qualify_results(*compat.receipts,activation=activation)
        read=compat.selection.prepared;adapter.validate(read.lease)
        return read

    def issue(self,adapter,compat,*,activation,max_component_steps):
        self._guard(adapter)
        if type(max_component_steps)is not int or not 1<=max_component_steps<=4096:raise ValueError('bounded component expiry required')
        read=self._source(adapter,compat,activation)
        out=ClockDiagnosticLease(read.selection_pin,read.lease.lineage,read.lease.bank_revision,read.lease.context_epoch,compat.activation_pin,
                tuple((p.role,p.key,p.page_revision,p.event)for p in read.role_pins),self._epoch,self._steps,self._last,max_component_steps)
        self._issued[out]=compat;return out

    def current(self,adapter,lease,*,activation):
        if type(lease)is not ClockDiagnosticLease or lease not in self._issued:return ClockQualification('foreign_or_detached_clock_lease')
        try:self._guard(adapter)
        except (ValueError,RuntimeError):return ClockQualification('stale_component_scope')
        if lease.observed_component_epoch!=self._epoch:return ClockQualification('observed_clock_incarnation_changed')
        elapsed=self._steps-lease.component_step_label;old=lease.component_clock_state;now=self._last
        if now[:4]!=old[:4] or now[4]<old[4]or now[5]<old[5]or elapsed<0:return ClockQualification('component_clock_label_changed')
        domain=now[5]-old[5]if now[0]=='token'else elapsed
        if elapsed>=lease.max_component_steps or domain>=now[1]:return ClockQualification('component_expiry')
        try:self._source(adapter,self._issued[lease],activation)
        except ValueError:return ClockQualification('stale_component_source')
        return ClockQualification('current_observed_component_scope_only',True)
