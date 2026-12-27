"""Wave 38 isolated native CPU replay, no live organism hooks.

One action per held epoch; measured cost of that action alone is fed to
the arbiter. The native exact witness/trace update contract is unchanged.
Every static comparison uses the same per-epoch clone/seal replay.
"""
from dataclasses import asdict,dataclass
from time import perf_counter_ns
import torch
from native_dual_time import HeldInput,replay,_seal
from metabolic_scheduler import ComputePolicy
from neuroenergetic_arbitration import Arbiter,Config,MODES,context_of
from neuroenergetic_meta_memory import MetaArbiter
from neuroenergetic_consolidation import Consolidator

PERIODIC=ComputePolicy(mode="periodic")
RESERVED=ComputePolicy(mode="metabolic_reserved")


@dataclass
class ArbitrationReplay:
    owner: object
    frames: list
    epoch_receipts: list
    native_calls: int
    trace_only_ticks: int
    witness_checks: int
    elapsed_ns: int
    selector_ns: int
    exploration: int
    drift_resets: int
    controller: object=None


def current_context(owner,held):
    # Current held input only. Same local release/retention expressions as
    # native Mesh here; bins are heuristic, not a correctness certificate.
    atp=held.zone_state[:,0].clamp(0,1)
    ado=held.zone_state[:,1].clamp_min(0)
    gain=float((atp/(1+(ado/.35)**2)).mean())
    r=max(.35,min(.92,owner.base_retention*(.75+.5*held.ach)))
    density=float((held.spikes>0).float().mean())
    return context_of(owner.n_population,owner.n_zones,owner.connections_per_source,
                      held.epoch.ticks,density,r,gain)


@torch.no_grad()
def run_schedule(owner,inputs,*,mode="adaptive",capture=False,config=Config(),recorded=None,controller=None):
    if (mode not in MODES+("adaptive","recorded") or type(capture) is not bool
            or type(config) is not Config):
        raise ValueError("arbitration replay mode")
    if mode=="adaptive" and capture:
        raise ValueError("cost learning is endpoint-only; audit recorded choices separately")
    if controller is not None and (mode!="adaptive" or type(controller) not in (Arbiter,MetaArbiter,Consolidator)
                                   or controller.config!=config or controller.pending is not None):
        raise ValueError("isolated measured controller contract")
    start=perf_counter_ns()
    state,inputs=_seal(owner,inputs)
    if mode=="recorded":
        if (type(recorded) is not tuple or len(recorded)!=len(inputs)
                or any(m not in MODES for m in recorded)):
            raise ValueError("recorded decision stream")
    elif recorded is not None:
        raise ValueError("unexpected recorded decisions")
    if mode=="adaptive" and len(inputs)+(controller.serial if controller is not None else 0)>config.max_decisions:
        raise ValueError("decision budget before replay")
    arb=(controller if controller is not None else Arbiter(config)) if mode=="adaptive" else None
    initial_exploration=arb.exploration if arb else 0
    initial_drifts=arb.drift_resets if arb else 0
    frames=[];receipts=[]
    native=trace=checks=selector=0
    for i,held in enumerate(inputs):
        context=None;decision=None
        if arb is not None:
            t=perf_counter_ns()
            context=current_context(state,held)
            decision=arb.choose(context,held.epoch.ticks)
            action=decision.mode
            selector+=perf_counter_ns()-t
        else:
            action=recorded[i] if mode=="recorded" else mode
        t=perf_counter_ns()
        out=replay(state,[held],enabled=action!="full",capture=capture,
                   policy=PERIODIC if action=="periodic" else RESERVED if action=="reserved" else None)
        elapsed=max(1,perf_counter_ns()-t)
        drift=False
        if arb is not None:
            t=perf_counter_ns()
            drift=arb.observe(decision,elapsed)
            selector+=perf_counter_ns()-t
        state=out.owner
        native+=out.native_calls;trace+=out.trace_only_ticks;checks+=out.witness_checks
        frames.extend(out.frames)
        receipts.append(dict(epoch=[held.epoch.start,held.epoch.end],mode=action,
                             context=asdict(context) if context is not None else None,
                             reason=decision.reason if decision is not None else mode,
                             exploratory=decision.exploratory if decision is not None else False,
                             past_estimates=decision.estimates if decision is not None else (),
                             measured_ns=elapsed,drift_reset=drift,native_calls=out.native_calls,
                             trace_only_ticks=out.trace_only_ticks,witness_checks=out.witness_checks))
    total=perf_counter_ns()-start
    assert native+trace==sum(x.epoch.ticks for x in inputs)
    assert state.total_steps==owner.total_steps+native+trace
    assert state.total_updates==owner.total_updates
    return ArbitrationReplay(state,frames,receipts,native,trace,checks,total,selector,
                             arb.exploration-initial_exploration if arb else 0,
                             arb.drift_resets-initial_drifts if arb else 0,arb)
