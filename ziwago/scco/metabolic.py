"""Opt-in, stateless sleep conductance regulator. No chemistry/load overrides."""
import math

MODES=('off','basal','apical','both','phase','calcium','calcium_costly')

def sleep_gains(mode, phase, atp, ado, previous_effective_load, *, replay=False):
    """Return basal/apical multipliers; preserve awake and explicit replay ticks.

    Previous measured effective load includes calcium; no extra physical clock.
    Values are engineering settings, not learned receptor parameters.
    """
    if mode not in MODES: raise ValueError('unknown metabolic mode')
    if phase not in ('awake','nrem','rem'): raise ValueError('unknown phase')
    if not all(math.isfinite(x) for x in (atp,ado,previous_effective_load)) or not 0<=atp<=1 or not 0<=ado<=1 or previous_effective_load<0:
        raise ValueError('invalid metabolic observation')
    if mode=='off' or phase=='awake' or replay: return 1.,1.
    release=atp/(1+(ado/.35)**2)
    gain=max(.08,min(1.,.12+.48*release**2,.22/max(.22,previous_effective_load)))
    return (gain if mode in ('basal','both','phase','calcium','calcium_costly') else 1.,gain if mode in ('apical','both','phase','calcium','calcium_costly') else 1.)


def phase_rate_scale(mode, phase, *, replay=False):
    """Transient target-rate receptor: no write to long-term neuron config."""
    if mode not in MODES or phase not in ('awake','nrem','rem'):
        raise ValueError('invalid phase regulation')
    if mode not in ('phase','calcium','calcium_costly') or phase == 'awake' or replay:
        return 1.0
    return .1 if phase == 'nrem' else .25


def replay_allowed(mode, phase, release, effective_load):
    """Admission of a single existing tagged replay, not an extra clock."""
    if mode not in MODES or phase not in ('awake','nrem','rem') or not math.isfinite(release) or not 0<=release<=1 or not math.isfinite(effective_load) or effective_load<0:
        raise ValueError('invalid replay observation')
    return mode not in ('phase','calcium','calcium_costly') or (phase == 'nrem' and release >= .65 and effective_load <= .35)


def calcium_policy(mode, phase, *, replay=False):
    """Extra calcium clearance and explicit dimensionless model load per removed trace unit.

    This is a sensitivity experiment, not a measured biochemical pump law.
    No extra clearance during wake or admitted replay; old modes are unchanged.
    """
    if mode not in MODES or phase not in ('awake','nrem','rem'):
        raise ValueError('invalid calcium regulation')
    if mode not in ('calcium','calcium_costly') or phase == 'awake' or replay:
        return 1., 0.
    return (8. if phase == 'nrem' else 4.), (.25 if mode == 'calcium' else 4.)
