"""Isolated reference dynamics; milliseconds, normalized state, no Flat integration."""
import math


def relax(state, target, tau, dt):
    if not all(map(math.isfinite, (state, target, tau, dt))) or tau <= 0 or dt < 0:
        raise ValueError('invalid relaxation parameters')
    a = -math.expm1(-dt / tau)
    return (1-a)*state + a*target


def receptor_availability(available, occupied, desensitize, recover, dt):
    """Exact availability update for held occupancy; rates in inverse ms."""
    if not all(map(math.isfinite, (available, occupied, desensitize, recover, dt))) or not (0 <= available <= 1 and 0 <= occupied <= 1) or min(desensitize, recover, dt) < 0:
        raise ValueError('invalid receptor state')
    rate = recover + desensitize * occupied
    if not math.isfinite(rate):
        raise ValueError('rate overflow')
    if rate == 0 or dt == 0:
        return available
    a = -math.expm1(-rate * dt)
    return (1-a)*available + a*(recover/rate)


def memory_step(state, drive, taus, dt):
    """Independent leaky traces with held drive; not a recurrent network yet."""
    if len(state) != len(taus) or not state:
        raise ValueError('invalid trace geometry')
    return tuple(relax(x, drive, tau, dt) for x,tau in zip(state,taus))
