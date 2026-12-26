"""Read-only quantitative diagnostics of current volume and ATP/ADO actuators.

No model reconfiguration, no G3 access, no inference or learning calls.
These budgets use the model's normalized/index-space variables, not moles,
energy, physical anatomical distance, or fitted receptor concentrations.
"""
import math
import torch


def _vector(value, name):
    if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
            or not value.is_floating_point() or value.ndim != 1 or value.numel() == 0):
        raise ValueError(f"{name} must be a nonempty floating vector")
    result = value.detach().to(device="cpu", dtype=torch.float64, copy=True)
    lo, hi = map(float, torch.aminmax(result))
    if not math.isfinite(lo) or not math.isfinite(hi) or lo < 0:
        raise ValueError(f"{name} must contain finite nonnegative values")
    return result


def no_budget(previous_no, ca, next_no, kernel, *, dt_ms=1.0, tau_ms=1000.):
    """Audit the present zero-padded source blur, not a reaction-diffusion PDE.

    The scalar ledger predicts decayed old mass plus the fraction of each
    held source admitted by the finite index domain. Zero-padding truncation
    is explicitly accounted for, never misidentified as numerical loss.
    """
    previous, calcium, observed, weights = (
        _vector(value, name) for value, name in (
            (previous_no, "previous_no"), (ca, "ca"), (next_no,"next_no"), (kernel,"kernel")))
    # Native conv1d uses kernel.to(ca); measure that effective sampled
    # stencil rather than a higher-precision owner tensor in mixed dtype.
    weights = weights.to(dtype=ca.dtype).to(dtype=torch.float64)
    if not bool(torch.isfinite(weights).all()):
        raise ValueError("NO stencil conversion exceeds finite representation")
    n = previous.numel()
    if calcium.shape != previous.shape or observed.shape != previous.shape or weights.numel() % 2 != 1:
        raise ValueError("NO vectors must share width and kernel must be odd")
    dt, tau = float(dt_ms), float(tau_ms)
    if not math.isfinite(dt) or dt < 0 or not math.isfinite(tau) or tau <= 0:
        raise ValueError("NO time constants must be finite and physical")
    radius = weights.numel() // 2
    idx = torch.arange(n)
    # torch conv1d uses correlation: source j contributes kernel[k] at
    # i=j+radius-k, valid when i is inside [0,n-1].
    lo = (idx + radius - (n - 1)).clamp(0, weights.numel()-1)
    hi = (idx + radius).clamp(0, weights.numel()-1)
    prefix = torch.cat((torch.zeros(1, dtype=torch.float64), weights.cumsum(0)))
    coverage = prefix[hi+1] - prefix[lo]
    source = torch.where(calcium > .5, calcium, torch.zeros_like(calcium))
    ratio = dt / tau
    decay = math.exp(-ratio)
    integral = (dt if ratio == 0 else dt * (-math.expm1(-ratio) / ratio)
                if ratio < 1e-8 else tau * -math.expm1(-ratio))
    old_mass = float(previous.sum())
    observed_mass = float(observed.sum())
    retained = old_mass * decay
    nominal = float(source.sum()) * float(weights.sum()) * integral
    admitted = float((source * coverage).sum()) * integral
    expected = retained + admitted
    result = {"old_mass": old_mass, "decay_loss": old_mass-retained,
              "retained_old_mass": retained, "nominal_held_source": nominal,
              "admitted_held_source": admitted, "truncated_source": nominal-admitted,
              "expected_new_mass": expected,"observed_new_mass": observed_mass,
              "closure_residual": observed_mass-expected}
    if not all(math.isfinite(x) for x in result.values()):
        raise ValueError("NO ledger exceeds finite representation")
    return result


def release_covariance(atp, ado, *, active_mask=None):
    """Report exact E*g(A) covariance decomposition on selected zones."""
    energy, adenosine = _vector(atp,"atp"), _vector(ado,"ado")
    if energy.shape != adenosine.shape or bool((energy>1).any()) or bool((adenosine>1).any()):
        raise ValueError("ATP/ADO must share shape and be in [0,1]")
    if active_mask is not None:
        if (not isinstance(active_mask,torch.Tensor) or active_mask.dtype != torch.bool
                or active_mask.shape != energy.shape):
            raise ValueError("active mask must be a matching bool vector")
        mask=active_mask.detach().to(device="cpu")
        if not bool(mask.any()):
            raise ValueError("at least one active zone is required")
        energy,adenosine=energy[mask],adenosine[mask]
    receptor=1.0/(1.0+(adenosine/.35).square())
    release=energy*receptor
    mean_e,mean_g=float(energy.mean()),float(receptor.mean())
    cov=float(((energy-mean_e)*(receptor-mean_g)).mean())
    mean_r=float(release.mean())
    return {"selected_zones": int(energy.numel()),"mean_atp": mean_e,
            "mean_ado": float(adenosine.mean()),"mean_a1_retention":mean_g,
            "covariance_atp_retention":cov,"mean_release":mean_r,
            "mean_field_product":mean_e*mean_g,
            "closure_residual":mean_r-mean_e*mean_g-cov,
            "minimum_release":float(release.min()),"release_by_selected_zone":release.tolist()}
