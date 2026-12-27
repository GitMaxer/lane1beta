"""Night Lab 03: offline chronological dormant-Ca and pump-load receipt audit.

No live rules/weights/phase decisions are changed. This tool reports the gap
between measured current native load and a separately defined counterfactual
held-clearance accounting law. It requires a fully materialized starting
anchor and one unaggregated native physical event frame per elapsed tick.
Incomplete history is not repaired with a guessed phase or zero-filled Ca.
"""
from __future__ import annotations

import argparse
import math
import json
import re
from numbers import Real

import torch


_PHASES = ('awake', 'nrem', 'rem')


def _scalar(name, value, *, minimum=0., maximum=None):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(float(value)) or value < minimum
            or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} must be finite in admitted range')
    return float(value)



def _positive(name, value):
    value = _scalar(name, value)
    if value <= 0.:
        raise ValueError(f'{name} must be positive')
    return value


def _bounded_calcium_load(ca, half):
    total = ca + half
    return ca / total if math.isfinite(total) else 1. / (1. + half / ca)


def capture_anchor(core):
    """Capture only a known synchronized anchor; never project missing history."""
    from ziwago.organism.trainer_handoff import data_sha256
    tick = core.chemistry.tick
    cortex, life = core.moe_cortex, core.life
    if (type(tick) is not int or tick < 0 or cortex.global_clock_tick != tick
            or life.previous_load_tick != tick):
        raise ValueError('anchor physical/load clocks must agree')
    if tuple(cortex.column_last_active_tick) != (tick,) * len(cortex.columns):
        raise ValueError('anchor must materialize all zonal calcium; dormant history is unknown')
    ca = [_scalar('initial calcium', float(col.pyr.ca.detach().double().mean()))
          for col in cortex.columns]
    return dict(tick=tick, calcium=ca, last_observed_load=life.previous_load.tolist(),
                raw_state_sha256=data_sha256(core.export_runtime_state()))


def capture_frame(core, out):
    """Borrow an actual completed physical frame and read its owner receipts.

    This is scalar-only after capture, no snapshot hooks, no evaluation override,
    and no modifications to the owner or to the returned frame. CPU fixture
    use only; no GPU overhead or checkpoint migration claim.
    """
    chem, cortex, life = core.chemistry, core.moe_cortex, core.life
    frames = out.zone_event_frames
    if len(frames) != 1:
        raise ValueError('require exactly one unaggregated physical event frame')
    frame = frames[0]
    tick = chem.tick
    if (type(tick) is not int or tick < 1 or frame.tick_id != tick
            or cortex.global_clock_tick != tick or life.previous_load_tick != tick):
        raise ValueError('stale physical/load receipt')
    n = len(cortex.columns)
    ids = tuple(frame.active_zone_ids)
    if (not ids or len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < n for i in ids)
            or ids != tuple(out.active_expert_ids)):
        raise ValueError('invalid active zone identity receipt')
    spikes = frame.spikes_by_zone.detach()
    if spikes.device.type != 'cpu':
        raise ValueError('offline receipt probe requires CPU physical frame')
    if (spikes.ndim != 3 or spikes.shape[0] != n or spikes.shape[1] < 1 or spikes.shape[2] < 1
            or not bool(((spikes == 0) | (spikes == 1)).all())):
        raise ValueError('require binary physical event receipt per zone')
    if any(bool(spikes[z].any()) for z in range(n) if z not in ids):
        raise ValueError('dormant zone cannot contain emitted physical events')
    if chem.phase not in _PHASES:
        raise ValueError('unknown phase in calcium policy')
    p = chem.physiology_cfg
    phase_changed = any(e.get('tick') == tick and e.get('event') == 'transition'
                        for e in chem.phase_events)
    chemistry_enabled = bool(getattr(core, 'chemistry_actuation_enabled', True))
    dt = _positive('physiology dt', chem.last_inputs['dt_ms'])
    rows = []
    for z, col in enumerate(cortex.columns):
        pool = col.pyr
        active = z in ids
        if pool.ca.device.type != 'cpu':
            raise ValueError('offline receipt probe requires CPU calcium owner')
        if not torch.equal(spikes[z], col._last_s.detach()):
            raise ValueError('current physical spike receipt does not match zonal owner')
        last = cortex.column_last_active_tick[z]
        if type(last) is not int or not 0 <= last <= tick or active != (last == tick):
            raise ValueError('active zone and materialization clock disagree')
        zone_dt = _positive('neuron dt', pool.cfg.dt)
        if zone_dt != dt:
            raise ValueError('this receipt law requires one shared physical interval')
        scale = _scalar('clearance scale', col._mod_ctx.get('scco_ca_scale', 1.), minimum=1., maximum=8.)
        cost = _scalar('explicit calcium pump cost', col._mod_ctx.get('scco_ca_cost', 0.))
        tau = _positive('calcium tau', pool.cfg.tau_ca)
        owner_atp = _scalar('ATP owner', float(chem.zone_atp[z]), maximum=1.)
        owner_ado = _scalar('Ado owner', float(chem.zone_ado[z]), maximum=1.)
        energy_match = bool(pool.external_energy and torch.equal(
            pool.energy, torch.full_like(pool.energy, owner_atp)))
        ado_match = bool(pool.external_energy and torch.equal(
            pool.ado_i, torch.full_like(pool.ado_i, owner_ado if chemistry_enabled else 0.)))
        age = tick - last
        # This is the existing latest-held idle projection, not an observed Ca
        # value in dormant zones. Only the active materialized value is native
        # evidence of the current trace state.
        projected = pool.project_idle_state(age * dt, calcium_clearance_scale=scale)['ca']
        observed_ca = _scalar('observed calcium', float(life.previous_ca_by_zone[z]))
        native_removed = _scalar('current active pump removed', pool.last_scco_ca_removed) if active else None
        # Independently reconstruct the recorded load as currently specified,
        # using only actual active currents (not a dormant stale tensor).
        load_reconstructed = float(life.cfg.baseline_load)
        if active:
            current = (float(pool.last_i_ff.abs().mean()) + float(pool.last_i_fb.abs().mean())
                       + float(pool.last_i_inh.abs().mean()) + 1.5 + float(pool.noise.abs().mean()))
            load_reconstructed += (float(col._last_s.float().mean()) / life.cfg.spike_reference_per_ms
                                   + current / life.cfg.current_reference)
            load_reconstructed += cost * native_removed
        rows.append(dict(zone=z, active=active, last_materialized_tick=last, tau_ms=tau,
                         clearance_scale=scale, pump_unit_cost=cost,
                         emitted_mean=float(spikes[z].double().mean()),
                         stored_ca=_scalar('stored calcium', float(pool.ca.detach().double().mean())),
                         latest_held_projection=_scalar('projected calcium', float(projected.detach().double().mean())),
                         observed_load=_scalar('observed load', float(life.previous_load[z])),
                         observed_ca=observed_ca if active else None,
                         physiology_input_ca_value=observed_ca,
                         load_reconstructed=load_reconstructed,
                         raw_load_reconstruction_error=float(life.previous_load[z])-load_reconstructed,
                         active_removed_receipt=native_removed,
                         explicit_pump_load=cost * native_removed if active else 0.,
                         atp=owner_atp, ado=owner_ado,
                         atp_mirror_match=energy_match, ado_mirror_match=ado_match,
                         raw_load_applied=float(chem.zone_load[z]),
                         effective_load_applied=float(chem.last_inputs['effective_load'][z])))
    return dict(tick=tick, time_ms=float(chem.time_ms), phase=chem.phase,
                phase_transition_in_step=phase_changed, dt_ms=dt, active_zone_ids=list(ids), zones=rows,
                baseline_load=float(life.cfg.baseline_load),
                physiology=dict(atp_recovery_tau_ms=p.atp_recovery_tau_ms,
                                atp_burn_per_ms=p.atp_burn_per_ms,
                                sleep_recovery_multiplier=p.sleep_recovery_multiplier,
                                ado_production_per_ms=p.ado_production_per_ms,
                                ado_clearance_tau_ms=p.ado_clearance_tau_ms,
                                sleep_ado_clearance_multiplier=p.sleep_ado_clearance_multiplier,
                                ca_load_gain=p.calcium_load_gain,
                                ca_half=p.calcium_half_saturation))


def held_atp_ado_step(atp, ado, effective_load, dt, phase, params):
    """One fixed-phase held load response; not a replay of whole physiology."""
    if phase not in _PHASES:
        raise ValueError('unknown held phase')
    atp = _scalar('ATP', atp, maximum=1.)
    ado = _scalar('Ado', ado, maximum=1.)
    load = _scalar('effective load', effective_load)
    dt = _positive('elapsed interval', dt)
    sleeping = phase != 'awake'
    recovery = (_positive('sleep recovery', params['sleep_recovery_multiplier'])
                if sleeping else 1.) / _positive('recovery tau', params['atp_recovery_tau_ms'])
    burn = _scalar('ATP burn', params['atp_burn_per_ms']) * load
    rate = _positive('held ATP rate', recovery + burn)
    target = recovery / rate
    atp_next = target + (atp - target) * math.exp(-rate * dt)
    clearance = (_positive('sleep clearance', params['sleep_ado_clearance_multiplier'])
                 if sleeping else 1.) / _positive('Ado tau', params['ado_clearance_tau_ms'])
    production = _scalar('Ado production', params['ado_production_per_ms']) * load
    rate = _positive('held Ado rate', clearance + production)
    target = production / rate
    ado_next = target + (ado - target) * math.exp(-rate * dt)
    return atp_next, ado_next


def audit_receipts(anchor, frames):
    """Return chronological counterfactuals vs actual measurements, on copies.

    Hypothesis, not a secretly changed physical protocol: if the per-tick
    extra clearance is physically effective in dormant cells, use the same
    held-k law as active steps, credit no emitted spike, and account for each
    explicit unit-cost source at its own tick. The second test compares the
    chronology to the native latest-held projection. Observed load is never
    re-labelled as hypothetical charge; unknown measurement Ca is not zero.
    """
    initial_tick = anchor['tick']
    if type(initial_tick) is not int or initial_tick < 0:
        raise ValueError('invalid initial tick')
    if not isinstance(anchor.get('raw_state_sha256'),str) or not re.fullmatch(r'[0-9a-f]{64}',anchor['raw_state_sha256']):
        raise ValueError('missing canonical initial state SHA256')
    ca = [_scalar('anchor Ca', value) for value in anchor['calcium']]
    n = len(ca)
    if not n or len(anchor['last_observed_load']) != n:
        raise ValueError('invalid anchor zone geometry')
    prior_load = [_scalar('anchor observed load', v) for v in anchor['last_observed_load']]
    previous_rows = None
    tick = initial_tick
    rows_all = []
    totals = [dict(zone=z, dormant_ticks=0, dormant_counterfactual_pump_load_ms=0.,
                   native_active_pump_load_ms=0., counterfactual_active_pump_load_ms=0.) for z in range(n)]
    for frame in frames:
        if type(frame['tick']) is not int or frame['tick'] != tick + 1:
            raise ValueError('incomplete or non-contiguous physical chronology')
        tick = frame['tick']
        if frame['phase'] not in _PHASES or type(frame['phase_transition_in_step']) is not bool:
            raise ValueError('missing or invalid physical phase receipt')
        dt = _positive('physical dt', frame['dt_ms'])
        zones = frame['zones']
        if len(zones) != n or [r['zone'] for r in zones] != list(range(n)):
            raise ValueError('zone identity/coverage mismatch')
        if [r['raw_load_applied'] for r in zones] != prior_load:
            raise ValueError('load receipt must apply the previous tick, not current observation')
        ids = tuple(frame['active_zone_ids'])
        if (not ids or len(ids) != len(set(ids)) or any(type(i) is not int or not 0 <= i < n for i in ids)
                or set(ids) != {z for z,r in enumerate(zones) if r['active'] is True}):
            raise ValueError('active zone receipt mismatch')
        rows = []
        for z, native in enumerate(zones):
            tau = _positive('Ca tau', native['tau_ms'])
            k = _scalar('Ca clearance', native['clearance_scale'], minimum=1., maximum=8.)
            cost = _scalar('Ca pump cost', native['pump_unit_cost'])
            s = _scalar('emitted mean', native['emitted_mean'], maximum=1.)
            active = native['active']
            if type(active) is not bool or (not active and s != 0.):
                raise ValueError('dormant events are not reconstructed')
            observed_load = _scalar('raw observed load', native['observed_load'])
            receipt = native['active_removed_receipt']
            if active:
                pump_native = cost * _scalar('native active removed', receipt)
                if native['observed_ca'] is None:
                    raise ValueError('active zone has no calcium observation')
            else:
                if receipt is not None or native['observed_ca'] is not None:
                    raise ValueError('dormant zone cannot submit a stale active receipt')
                pump_native = 0.
            if native['explicit_pump_load'] != pump_native:
                raise ValueError('native explicit pump receipt is inconsistent')
            ca_before = ca[z]
            # Inactive clock uses held clearance without invented spikes;
            # active comparison uses the actual binary event mean.
            dt_over_tau = dt / tau
            if not math.isfinite(k * dt_over_tau):
                raise ValueError('clearance ratio exceeds finite offline receipt range')
            expected_removed = ca_before * math.exp(-dt_over_tau) * (-math.expm1(-(k - 1.) * dt_over_tau))
            ca[z] = _scalar('chronological Ca survivor + events', ca_before * math.exp(-k * dt_over_tau) + s)
            expected_pump = _scalar('chronological explicit pump load', cost * expected_removed)
            missing = expected_pump if not active else 0.
            projection = _scalar('latest-held projection', native['latest_held_projection'])
            stored = _scalar('stored calcium', native['stored_ca'])
            ca_observed_for_physiology = _scalar('calcium supplied to physiology', native['physiology_input_ca_value'])
            ca_half = _positive('Ca half saturation', frame['physiology']['ca_half'])
            gain = _scalar('Ca load gain', frame['physiology']['ca_load_gain'])
            # Separate model sensitivity: no hidden addition to explicit pump
            # load. Unobserved real Ca is not asserted to be physiologically
            # measured; this comparison is merely a potential load term.
            hidden_ca_signal = (gain * (_bounded_calcium_load(ca[z], ca_half)
                                        - _bounded_calcium_load(ca_observed_for_physiology, ca_half))
                                if not active else None)
            sums = totals[z]
            if not active:
                sums['dormant_ticks'] += 1
                sums['dormant_counterfactual_pump_load_ms'] = _scalar(
                    'cumulative dormant pump exposure', sums['dormant_counterfactual_pump_load_ms'] + dt * missing)
            else:
                sums['native_active_pump_load_ms'] = _scalar(
                    'cumulative native pump exposure', sums['native_active_pump_load_ms'] + dt * pump_native)
                sums['counterfactual_active_pump_load_ms'] = _scalar(
                    'cumulative chronological pump exposure', sums['counterfactual_active_pump_load_ms'] + dt * expected_pump)
            sensitivity = None
            if previous_rows is not None and not frame['phase_transition_in_step']:
                prev = previous_rows[z]
                # The current physiology consumes the previous observation.
                # Test a single held-phase local response by altering only the
                # uncharged dormant pump term from that previous interval.
                applied = _scalar('applied effective load', native['effective_load_applied'])
                a0, d0 = prev['native']['atp'], prev['native']['ado']
                native_pred = held_atp_ado_step(a0, d0, applied, dt, frame['phase'], frame['physiology'])
                actual = (native['atp'], native['ado'])
                err = max(abs(x-y) for x,y in zip(actual, native_pred))
                if err <= 2e-13:
                    modified = held_atp_ado_step(a0, d0, applied + prev['dormant_counterfactual_pump_load'],
                                                 dt, frame['phase'], frame['physiology'])
                    sensitivity = dict(status='one_step_isolated_pump_only', baseline_error=err,
                                       applied_load=applied, hypothetical_applied_load=applied + prev['dormant_counterfactual_pump_load'],
                                       atp_delta=modified[0]-native_pred[0], ado_delta=modified[1]-native_pred[1])
                else:
                    sensitivity = dict(status='abstain_held_phase_baseline_not_reproduced', baseline_error=err)
            rows.append(dict(zone=z, native=dict(native), chronological_ca_before=ca_before,
                             chronological_ca_after=ca[z], chronological_extra_removed=expected_removed,
                             chronological_pump_load=expected_pump,
                             dormant_counterfactual_pump_load=missing,
                             potential_missing_dormant_ca_signal_load=hidden_ca_signal,
                             materialized_ca_error=stored-ca[z] if active else None,
                             latest_held_projection_error=projection-ca[z],
                             sensitivity=sensitivity))
        rows_all.append(dict(tick=tick, phase=frame['phase'], dt_ms=dt, zones=rows))
        prior_load = [r['observed_load'] for r in zones]
        previous_rows = rows
    return dict(protocol='offline_chronological_held_clearance_hypothesis_v1',
                anchor_sha256=anchor['raw_state_sha256'], initial_tick=initial_tick,
                tick_count=tick-initial_tick, totals=totals, frames=rows_all,
                limitations=['not live charge', 'not calibrated physical energy',
                             'not full counterfactual phase trajectory'])


def run_native_fixture(case='mixed', mode='calcium_costly', *, capture=True, digest_each_tick=False):
    """Reduced native experiment with an explicit B=1 3×32 route schedule."""
    from test_scco_integration import reduced
    from ziwago.organism.trainer_handoff import data_sha256
    if case not in ('nrem_all', 'mixed', 'always_active'):
        raise ValueError('unsupported case')
    c=reduced(83,zones=3,width=32)
    c.learning_enabled=False
    c.scco_metabolic_mode=mode
    for col in c.moe_cortex.columns:
        col.pyr.ca.fill_(3.)
        col.pyr.refr.fill_(100.)
        col.pyr.cfg.tau_ca=400.
    anchor = capture_anchor(c) if capture else None
    frames = []
    hashes = []
    for i in range(16):
        if i==(8 if case=='mixed' else 0):
            c.chemistry.request_sleep()
        out=c.life.tick(c,torch.ones(64),
                        route_lock_ids=[1,2] if case=='always_active' or i>=14 else [0,1],
                        capture_refractory_dwell=True)
        if digest_each_tick:
            hashes.append((c.chemistry.tick, data_sha256(c.export_runtime_state()),
                           data_sha256(out.zone_event_frames[-1].spikes_by_zone)))
        if capture:
            frames.append(capture_frame(c,out))
    result=audit_receipts(anchor,frames) if capture else None
    return dict(case=case, mode=mode, report=result, raw_hashes=hashes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case',choices=('nrem_all','mixed','always_active'),default='mixed')
    p.add_argument('--mode',choices=('off','calcium','calcium_costly'),default='calcium_costly')
    p.add_argument('--parity',action='store_true',help='compare observed vs plain native hashes')
    opts=p.parse_args()
    report=run_native_fixture(opts.case,opts.mode,digest_each_tick=opts.parity)
    if opts.parity:
        plain=run_native_fixture(opts.case,opts.mode,capture=False,digest_each_tick=True)
        report['observer_parity']=plain['raw_hashes']==report['raw_hashes']
    print(json.dumps(report,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
