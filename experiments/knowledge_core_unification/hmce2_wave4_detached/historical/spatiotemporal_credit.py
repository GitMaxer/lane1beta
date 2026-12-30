"""Opt-in Wave 4 local receiver policy. No changes to forward logits or defaults.

Only a consumed native SLL prediction can activate teaching. Actual event
sources, native deltas and exact owners define the allowed support. The
readout teaching vector can shed overlap with *previous* phase observations;
this is a local learning rule, not a second decoder or a backprop derivative.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

_ACTIVE = ContextVar("hmce2_credit", default=None)
PHASES = ("onset", "content", "closure")
# D1–D7: sensory text/vector, role, relation, provenance, salience, continuity.
_PHASE = ((1., 1., .5, .5, .5, .8, .2),
          (.4, .4, 1., 1., .5, .5, .7),
          (.2, .2, .4, .6, .7, .5, 1.))
_SHAM = (1, 2, 0)


def bounded_delta(delta, gains, support):
    """Same existing support, no sign reversal; L2 budget never exceeds stock."""
    changed = delta * gains.to(delta).clamp(min=0., max=1.5) * support.to(delta)
    n = changed.norm()
    # Do not amplify above 1.5x the proposed local gain or resurrect zero credit.
    ratio = (delta.norm() / n.clamp_min(1e-20)).clamp(max=1.)
    return changed * ratio


class LocalCredit:
    def __init__(self, loop, trees, *, mode, grant, profile, position, closure,
                 prototypes, report):
        if mode not in ("stock", "causal", "sham") or type(grant) is not bool:
            raise ValueError("explicit credit policy")
        if type(position) is not int or position < 0 or type(closure) is not bool:
            raise ValueError("native teaching position and closure")
        profile.validate()
        self.loop, self.trees = loop, tuple(trees)
        self.mode, self.grant, self.profile = mode, grant, profile
        self.phase = 2 if closure else 0 if position == 0 else 1
        self.policy_phase = _SHAM[self.phase] if mode == "sham" else self.phase
        self.prototypes, self.report = prototypes, report
        self.out = None
        self.events = None

    @property
    def enabled(self):
        return self.grant and self.mode != "stock" and any(self.profile.known)

    @contextmanager
    def activate(self):
        marker = _ACTIVE.set(self)
        try:
            yield
        finally:
            _ACTIVE.reset(marker)

    def bind(self, out):
        if not getattr(out, "_credit_used", False):
            raise ValueError("native prediction not consumed")
        if self.out is not None:
            raise ValueError("credit reused")
        self.out = out

    def _record(self, kind, before, after, **extra):
        self.report.append(dict(kind=kind, phase=PHASES[self.phase],
                                policy_phase=PHASES[self.policy_phase],
                                norm_before=float(before.norm()),
                                norm_after=float(after.norm()),
                                delta_norm=float((after-before).norm()),
                                nonzero_before=int(before.count_nonzero()),
                                nonzero_after=int(after.count_nonzero()), **extra))

    def population(self, out, frames, delta):
        if not self.enabled:
            return delta
        if out is not self.out or len(frames) != delta.shape[0] or not frames:
            raise ValueError("wrong physical exposure")
        if any(f.mesh_final_source is None for f in frames):
            return delta  # legacy observations lack final-source evidence
        support = torch.stack([(f.mesh_final_source >= 0).any(dim=0) for f in frames])
        if support.shape != delta.shape:
            raise ValueError("wrong final source shape")
        if any(a.tick_id >= b.tick_id for a,b in zip(frames,frames[1:])):
            raise ValueError("unordered physical ticks")
        self.events = tuple(f.tick_id for f in frames)
        # Phase latency preferences operate only on real timestamped winners.
        t = torch.linspace(0., 1., len(frames), device=delta.device, dtype=delta.dtype)
        g = (1.25 - .5*t if self.policy_phase == 0 else
             1.25 - (t-.5).abs() if self.policy_phase == 1 else .75+.5*t)
        changed = bounded_delta(delta, g[:,None], support)
        self._record("mesh", delta, changed, ticks=list(self.events),
                     winners=int(support.sum()), event_ticks=int(support.any(1).sum()))
        return changed

    def _branch_gains(self, delta):
        # Unknown proposals are neutral, not absence of native knowledge.
        score = delta.new_tensor([abs(s) if k else 0. for s,k in
                                   zip(self.profile.scores,self.profile.known)])
        p = delta.new_tensor(_PHASE[self.policy_phase])
        return 1. + .5 * score * (2*p-1.)

    def basal(self, tree, delta, x, mask, evidence):
        if not self.enabled or self.out is None or evidence is None:
            return delta
        # Exact historical afferents and branch plateaus/drives supplied by
        # native receiver, not a fabricated address or a mutable last input.
        act, on = evidence
        active = ((act > 0) | (on > 0)).any(dim=(0,1))
        support = mask.bool() & (x.abs().amax(0)>0)[None,:] & active[:,None]
        # Distinguish stronger/weaker actual presynaptic contact participation.
        a = x.abs().mean(0)
        a = a / a.max().clamp_min(1e-12)
        gains = self._branch_gains(delta)[:,None] * (.75+.5*a[None,:])
        changed = bounded_delta(delta, gains, support)
        self._record("basal_contacts", delta, changed, owner=self.tree_index(tree),
                     eligible=int(support.sum()), branch_l1=changed.abs().sum(1).tolist())
        return changed

    def apical(self, tree, delta, evidence):
        if not self.enabled or self.out is None or evidence is None:
            return delta
        support = (evidence > 0).any(dim=0)
        changed = bounded_delta(delta, self._branch_gains(delta)[None,:], support)
        self._record("apical_contacts", delta, changed, owner=self.tree_index(tree),
                     eligible=int(support.sum()), branch_l1=changed.abs().sum(0).tolist())
        return changed

    def readout(self, read):
        if not self.enabled or self.out is None:
            return read
        before = read.detach()
        changed = before.clone()
        overlaps = []
        # Past phase vectors only. During sham, use cyclically wrong phase
        # assignment; the actual current vector is still stored in true phase.
        for phase in range(3):
            old = self.prototypes.get(phase)
            if old is None or phase == self.policy_phase:
                continue
            unit = old.to(read) / old.to(read).norm().clamp_min(1e-12)
            component = torch.dot(changed, unit)
            changed = changed - .5 * component * unit
            overlaps.append(float(component))
        # Never increase total readout learning norm.
        changed = changed * (before.norm()/changed.norm().clamp_min(1e-20)).clamp(max=1.)
        previous = self.prototypes.get(self.phase)
        self.prototypes[self.phase] = (before.clone() if previous is None
                                       else .8*previous+.2*before).detach()
        self._record("readout", before, changed, overlaps=overlaps)
        return changed

    def tree_index(self, tree):
        return next((i for i,t in enumerate(self.trees) if t is tree),None)


def current_credit(owner):
    value = _ACTIVE.get()
    return value if value is not None and (value.loop is owner or value.tree_index(owner) is not None) else None
