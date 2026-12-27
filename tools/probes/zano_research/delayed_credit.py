"""Bounded W25–30/W46 causal native contact qualification; no live owner API."""
from copy import deepcopy
from fractions import Fraction
import inspect
import json
import math

import torch

from ziwago.cortex import moe_cortex as _native
from ziwago.cortex.moe_cortex import CorticalSynapticMesh, MeshChemicalSnapshot
from ziwago.organism.physiology import OrganismPhysiology
from ziwago.core.predictive_plasticity_budget import reserve
from .native_factorized_dynamics import _source_guard
from .held_mesh_replay import _execution_context_supported

_LEARN = CorticalSynapticMesh.learn
_LEARN_CODE = (_LEARN.__code__, inspect.unwrap(_LEARN).__code__)


def _guard():
    _source_guard()
    f = CorticalSynapticMesh.learn
    if (f is not _LEARN or (f.__code__, inspect.unwrap(f).__code__) != _LEARN_CODE
            or not _execution_context_supported()
            or torch.get_default_dtype() != torch.float32):
        raise ValueError("unqualified native credit execution domain")


def _f(x):
    return Fraction(float(x))


def _l1(before, after):
    return sum((abs(_f(x)-_f(y)) for x,y in
                zip(before.flatten().tolist(), after.flatten().tolist())), Fraction(0))


def _fit(before, projected, energy, limit, price):
    """Finite feasibility search; no assumption of rounding monotonicity."""
    energy, limit, price = map(_f, (energy, limit, price))
    full = price*_l1(before, projected)
    best = (before.clone(), 0., Fraction(0), float(energy), Fraction(0))
    if full == 0 or limit <= 0:
        return best
    hi = min(1., float(limit/full))
    lo = 0.
    for i in range(54):
        scale = hi if i == 0 else (lo+hi)*.5
        if scale <= lo:
            break
        candidate = projected.clone() if scale == 1. else torch.lerp(before, projected, scale)
        cost = price*_l1(before, candidate)
        remain = energy-cost
        if remain >= 0:
            rounded = float(remain)
            if _f(rounded) > remain:
                rounded = math.nextafter(rounded, 0.)
            debit = energy-_f(rounded)
            if (cost <= debit <= limit and torch.equal(candidate>0, before>0)
                    and bool(torch.isfinite(candidate).all())
                    and bool(((candidate.sum(-1)-1.).abs() <= 2e-6).all())):
                best = (candidate, scale, cost, rounded, debit)
                lo = scale
                if i == 0:
                    break
                continue
        hi = scale
    return best


def _fixture(seed, delay, pulse, inverted):
    # All rows start exactly normalized, two protected contacts per source.
    # No live owner accepted from caller; both real owners are disposable.
    mesh = CorticalSynapticMesh(2, 8, seed=seed, connections_per_source=2)
    mesh.zone_targets[:,0,:] = torch.tensor([0,1])
    physiology = OrganismPhysiology(2)
    physiology.zone_atp.copy_(torch.tensor([.55,.95] if not inverted else [.95,.55],
                                          dtype=torch.float64))
    physiology.s.lactate = float(physiology.zone_atp.mean())
    latest = (torch.zeros_like(mesh.eligibility), torch.zeros_like(mesh.recurrent_eligibility))
    fast = tuple(torch.zeros_like(x) for x in latest)
    slow = tuple(torch.zeros_like(x) for x in latest)
    rf = tuple(torch.zeros_like(x) for x in latest)
    rs = tuple(torch.zeros_like(x) for x in latest)
    history = tuple(torch.zeros_like(x) for x in latest)
    observed = [[], []]
    previous_forecast = [0.,0.]
    for index in range(delay+1):
        spikes = torch.zeros(2,1,8)
        if pulse and index == 0:
            spikes[:,0,0] = 1.
        physiology.advance(spikes.abs().mean((1,2)).double(), dt_ms=1.)
        assert physiology.phase == "awake"
        # Capture actual measured ATP/ADO/load and receptor bundle, with
        # physical tick exactly aligned to native Mesh (starts at 1).
        g = physiology.bundle()
        state = torch.stack((physiology.zone_atp,physiology.zone_ado,
                             physiology.zone_load),dim=1).float()
        chemistry = MeshChemicalSnapshot(physiology.tick, physiology.phase, g, state)
        frame = mesh.integrate(spikes,torch.ones(2),chemistry,physiology.tick,
                               capture_eligibility=True)
        now = (frame.zonal_eligibility, frame.recurrent_eligibility)
        # Match the native rounded decay; saturation can obscure increments.
        # This is observed rounded residual, not pre-clamp reconstruction.
        for i, t in enumerate(now):
            event = (t-latest[i]*.85).clamp_min(0.)
            gate = (.15+.85*frame.local_chemical_gain[:,None,None]) if i==0 else 1.
            fast[i].mul_(.85).add_(event)
            slow[i].mul_(.975).add_(event)
            rf[i].mul_(.85).add_(event*gate)
            rs[i].mul_(.975).add_(event*gate)
            history[i].add_((t-history[i])/(index+1))
            observed[i].append(float(event.sum()))
            latest[i].copy_(t)
        if index < delay:
            previous_forecast = [reserve(p,float(x/(1+x)))
                                 for p,x in zip(previous_forecast,physiology.zone_load)]
    sample = chemistry.plasticity_at(mesh.last_tick_id)
    traces = {
        "native":latest, "native_budget":latest, "history":history,
        "dual":tuple(.2*f+.8*s for f,s in zip(fast,slow)),
        "dual_reliability":tuple(.2*f+.8*s for f,s in zip(rf,rs)),
        "trace_off":tuple(torch.zeros_like(x) for x in latest),
    }
    return mesh, physiology, sample, traces, observed, previous_forecast


def _trial(mesh, sample, credit, traces, cap):
    trial = deepcopy(mesh)
    before = (mesh.zone_connection_weights,mesh.recurrent_connection_weights)
    targets = (mesh.zone_targets,mesh.recurrent_targets)
    da = max(.25,min(2.,.5+sample.da_phasic))
    # Compute the actual FP32 candidate pre-normalization expression in
    # native order. Verify cap on represented values, not ideal floats.
    def proposals(scale):
        return tuple((mesh.learning_rate*scale*da*(sample.nmda_gain if i else 1.)
                      * e * credit[target])*(w>0)
                     for i,(e,target,w) in enumerate(zip(traces,targets,before)))
    scale = 1.
    raw = proposals(scale)
    raw_mass = sum((_l1(torch.zeros_like(d),d) for d in raw),Fraction(0))
    if cap is not None:
        scale = min(16.,float(_f(cap)/raw_mass)) if raw_mass else 0.
        for _ in range(64):
            ds = proposals(scale)
            if sum((_l1(torch.zeros_like(d),d) for d in ds),Fraction(0)) <= _f(cap):
                break
            scale *= .999999
        else:
            raise AssertionError("FP32 proposal cap")
    ds = proposals(scale)
    projected_mass = sum((_l1(torch.zeros_like(d),d) for d in ds),Fraction(0))
    norm = trial.learn(credit.unsqueeze(0),eligibility_by_tick=(traces[0],),
                       recurrent_eligibility_by_tick=(traces[1],),
                       plasticity_by_tick=(sample,),task_modulation=scale)
    after = (trial.zone_connection_weights,trial.recurrent_connection_weights)
    # Independent equation witness for native writable rows; none of its
    # values are used to mutate a Mesh owner.
    eligible = []
    for w,d,a in zip(before,ds,after):
        candidate = (w+d).clamp(0,1)
        rejected = ((w>0)&(candidate<=0)).any(-1,keepdim=True)
        candidate = torch.where(rejected,w,candidate)
        sums = candidate.sum(-1,keepdim=True)
        expected = torch.where(sums>1e-8,candidate/sums.clamp_min(1e-8),candidate)
        if scale==0:
            expected=w
        if not torch.equal(expected.view(torch.int32),a.view(torch.int32)):
            raise AssertionError("native writer equation mismatch")
        if not torch.equal(w>0,a>0):
            raise AssertionError("structural support changed")
        eligible.append((d!=0).any(-1)&~rejected.squeeze(-1))
    # Exclude untouched or rejected rows, whose native normalization could
    # otherwise masquerade as an energy-consuming learning action.
    accepted_target = torch.where(eligible[0].unsqueeze(-1),after[0],before[0])
    return {"raw_proposal_l1":float(raw_mass), "bounded_proposal_l1":float(projected_mass),
            "scale":scale, "native_actual_l1":float(sum((_l1(w,a) for w,a in zip(before,after)),Fraction(0))),
            "native_actual_l2":norm, "recurrent_unassigned_l1":float(_l1(before[1],after[1])),
            "zonal_contact_delta":[float(x) for x in (after[0][:,0,0]-before[0][:,0,0])],
            "eligible_rows":[int(x) for x in eligible[0].sum(-1)]}, accepted_target


def _budget(mesh,physiology,projected,forecast,price):
    body = deepcopy(physiology)
    paid = deepcopy(mesh)
    before = mesh.zone_connection_weights
    pool = body.zone_atp.clone()
    receipts = []
    awake = body.phase=="awake" and body.f_mod()>0.
    for q,energy in enumerate(pool.tolist()):
        floor = max(body.cfg.theta_energy,.5*forecast[q])
        limit = max(Fraction(0),_f(energy)-_f(floor)) if awake else Fraction(0)
        # Round capacity down before the finite search.
        budget = float(limit)
        if _f(budget)>limit:
            budget = math.nextafter(budget,0.)
        candidate,scale,cost,remaining,debit = _fit(before[q],projected[q],energy,budget,price)
        paid.zone_connection_weights[q].copy_(candidate)
        body.zone_atp[q] = remaining
        assert _l1(before[q],paid.zone_connection_weights[q])*_f(price)==cost
        actual = _f(energy)-_f(body.zone_atp[q])
        assert actual==debit and cost<=actual<=limit
        receipts.append({"zone":q,"atp_before":energy,"atp_after":remaining,
                         "forecast":forecast[q],"budget":budget,"scale":scale,
                         "native_projected_l1":float(_l1(before[q],projected[q])),
                         "shadow_accepted_l1":float(_l1(before[q],candidate)),
                         "price_cost":float(cost),"disposable_atp_debit":float(actual),
                         "shadow_contact_delta":float(candidate[0,0]-before[q,0,0])})
    body.s.lactate=float(body.zone_atp.mean())
    body._validate_owned_state()
    assert torch.equal(physiology.zone_atp,pool), "original ATP changed"
    assert torch.equal(paid.recurrent_connection_weights,mesh.recurrent_connection_weights)
    assert torch.equal(paid.zone_connection_weights>0,before>0)
    return receipts


@torch.no_grad()
def qualify(*,seed=71,delay=12,pulse=True,inverted=False):
    """Paired delayed credit on actual native contacts, bounded CPU fixture."""
    _guard()
    if (type(seed) is not int or not 0<=seed<=2**31-1 or
            type(delay) is not int or not 0<=delay<=32 or
            type(pulse) is not bool or type(inverted) is not bool):
        raise ValueError("bounded fixture controls")
    mesh,body,sample,traces,observed,forecast = _fixture(seed,delay,pulse,inverted)
    before = deepcopy(mesh)
    states = {}
    for mode,t in traces.items():
        signs = {}
        for sign in (-1,0,1):
            credit = torch.zeros(8)
            credit[0]=sign*.6
            credit[1]=-sign*.6
            report,projected = _trial(mesh,sample,credit,t,None if mode=="native" else .035)
            report["zones"] = _budget(mesh,body,projected,forecast,500.)
            signs[str(sign)] = report
        states[mode] = signs
    from .audit_factorized_settlement import assert_owner
    assert_owner(mesh,before)
    return {"seed":seed,"delay":delay,"pulse":pulse,"inverted":inverted,
            "tick":sample.tick_id,"physiology_tick":body.tick,
            "receptor_sample":{"da_phasic":sample.da_phasic,"nmda_gain":sample.nmda_gain},
            "observed_zonal_increments":observed[0],"observed_recurrent_increments":observed[1],
            "results":states,"actual_live_debit":0.0,
            "scope":"disposable native Mesh writer + measured disposable ATP owner; heuristic pricing, not G3/trainer or biological energy"}


if __name__ == "__main__":
    print(json.dumps([qualify(seed=s,delay=d,pulse=p,inverted=i)
                      for s in (71,83,97) for d in (0,12,32)
                      for p,i in ((True,False),(True,True),(False,False))],indent=2))
