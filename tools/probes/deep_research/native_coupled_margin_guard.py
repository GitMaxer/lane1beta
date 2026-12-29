"""Research V630: joint bounded write preserving full-vocabulary old margins.

Exact score freezing is a strict subset of the feasible margin region. A
single common scale preserves relative target/rival proposals and can admit
a joint update that neither independent column write admits. No inference
routing: only training-time directional writes to explicitly named columns.
"""
from __future__ import annotations
import math
import torch

class CoupledMarginGuard:
    @torch.no_grad()
    def __init__(self, weights, features, targets, eos, *, margin=.1, tol=2e-6):
        if (weights.ndim != 2 or not weights.is_floating_point()
                or features.ndim != 2 or features.shape[1] != weights.shape[0]
                or not 1 <= len(features) <= 256 or weights.shape[1] < 3
                or targets.shape != (len(features),) or targets.dtype != torch.long
                or type(eos) is not int or not 0 <= eos < weights.shape[1]
                or not 0 < margin <= 1 or not 0 < tol <= 2e-6
                or not bool(torch.isfinite(features).all())
                or bool(((targets < 0) | (targets >= weights.shape[1])).any())):
            raise ValueError("invalid bounded margin inventory")
        self.x = features.to(device=weights.device, dtype=torch.float64).clone()
        self.y = targets.to(weights.device).clone()
        self.eos = eos
        self.row = torch.arange(len(self.x), device=weights.device)
        self.cont = self.y != eos
        self.shape = tuple(weights.shape)
        self.dtype = weights.dtype
        self.device = weights.device
        self.tol = float(tol)
        self.scores = self._table(weights)
        content, role = self._gaps(self.scores)
        self.content_floor = torch.minimum(content, torch.full_like(content, margin))
        self.role_floor = torch.minimum(role, torch.full_like(role, margin))
        self.writes = self.transactions = 0

    @torch.no_grad()
    def _table(self, weights):
        self._geometry(weights)
        values = torch.cat([self.x @ weights[:, i:i+2048].double()
                            for i in range(0, weights.shape[1], 2048)], dim=1)
        if not bool(torch.isfinite(values).all()):
            raise ValueError("nonfinite full-vocabulary scores")
        return values

    def _geometry(self, weights):
        if (tuple(weights.shape) != self.shape or weights.dtype != self.dtype
                or weights.device != self.device):
            raise ValueError("foreign weight geometry")

    @torch.no_grad()
    def _gaps(self, scores):
        yv = scores[self.row, self.y]
        others = scores.clone()
        others[self.row, self.y] = -torch.inf
        others[:, self.eos] = -torch.inf
        gap = yv - others.max(dim=1).values
        role = torch.where(self.cont, yv - scores[:, self.eos], gap)
        return torch.where(self.cont, gap, torch.zeros_like(gap)), role

    @torch.no_grad()
    def _shortfalls(self, scores):
        content, role = self._gaps(scores)
        c = float((self.content_floor[self.cont] - content[self.cont]).clamp_min(0).max()) if bool(self.cont.any()) else 0.
        r = float((self.role_floor-role).clamp_min(0).max())
        return c, r

    @staticmethod
    def _radius_scale(old, delta, radius):
        if not math.isfinite(radius) or radius <= 0:
            raise ValueError("invalid source radius")
        a = float(delta.square().sum())
        b = float(old @ delta)
        gap = radius*radius - float(old.square().sum())
        if gap < -1e-7*max(1.,radius*radius):
            raise ValueError("current column outside source radius")
        if a <= 1e-24:
            return 1.
        gap = max(0.,gap)
        disc = math.sqrt(max(0., b*b+a*gap))
        # Positive sphere root, avoiding cancellation for b > 0.
        result = gap/(disc+b) if b>0 else (disc-b)/a
        return min(1.,max(0.,result))

    @torch.no_grad()
    def _limit(self, slack, slope, relevant):
        if bool((slack[relevant] < -self.tol).any()):
            raise RuntimeError("current old margin already outside floor")
        adverse = relevant & (slope < 0.)
        if not bool(adverse.any()):
            return 1.
        return min(1.,max(0.,float((slack[adverse].clamp_min(0.)/(-slope[adverse])).min())))

    @torch.no_grad()
    def _margin_scale(self, cols, ds):
        """Check ALL rivals, reducing unchanged competitors by maximum score.

        For each row and changed rival c: margin slope = delta_y - delta_c.
        For unchanged rivals: slope is identical (delta_y), so their maximum
        score exactly identifies the tightest constraint; no top-k truncation.
        """
        target_scores = self.scores[self.row, self.y]
        target_delta = torch.zeros_like(target_scores)
        for i,c in enumerate(cols):
            match = self.y == c
            target_delta[match] = ds[match,i]
        scale = 1.
        for i,c in enumerate(cols):
            relevant = self.y != c
            floor = torch.where(self.cont & (c != self.eos), self.content_floor, self.role_floor)
            slack = target_scores - self.scores[:,c] - floor
            scale = min(scale, self._limit(slack,target_delta-ds[:,i],relevant))
        unchanged = self.scores.clone()
        unchanged[:,cols] = -torch.inf
        unchanged[self.row,self.y] = -torch.inf
        unchanged[:,self.eos] = -torch.inf
        competitor = unchanged.max(dim=1).values
        floor = torch.where(self.cont,self.content_floor,self.role_floor)
        slack = target_scores-competitor-floor
        scale = min(scale,self._limit(slack,target_delta,torch.isfinite(competitor)))
        if self.eos not in cols:
            slack = target_scores-self.scores[:,self.eos]-self.role_floor
            scale = min(scale,self._limit(slack,target_delta,self.cont))
        return scale

    @torch.no_grad()
    def apply(self, weights, proposals, radii):
        """One atomic scale for actual caller-proposed column delta vectors.

        A zero feasible scale is an explicit no-write. No radial rescaling,
        clipped-floor drift, partial write or silently missing competitor.
        """
        self._geometry(weights)
        if not isinstance(proposals,dict) or not proposals or set(proposals)!=set(radii):
            raise ValueError("explicit matching proposal/radius inventory required")
        if any(type(c) is not int or not 0<=c<self.shape[1] for c in proposals):
            raise ValueError("invalid proposal column")
        cols=sorted(proposals)
        old={c:weights[:,c].clone() for c in cols}
        delta={}
        for c in cols:
            v=proposals[c]
            if (not isinstance(v,torch.Tensor) or v.shape!=old[c].shape
                    or not bool(torch.isfinite(v).all())):
                raise ValueError("invalid actual proposal vector")
            delta[c]=v.to(self.x).clone()
            current=self.x@old[c].double()
            if float((current-self.scores[:,c]).abs().max())>1e-9:
                raise RuntimeError("foreign modification of touched column")
        ds=torch.stack([self.x@delta[c] for c in cols],dim=1)
        if not bool(torch.isfinite(ds).all()):
            raise ValueError("nonfinite proposal score displacement")
        margin_scale=self._margin_scale(cols,ds)
        norm_scale=min(self._radius_scale(old[c].double(),delta[c],float(radii[c])) for c in cols)
        scale=min(margin_scale,norm_scale)
        new={c:(old[c].double()+scale*delta[c]).to(old[c]) for c in cols}
        if any(not bool(torch.isfinite(new[c]).all())
               or float(new[c].double().norm())>float(radii[c])+1e-6*max(1.,float(radii[c])) for c in cols):
            raise RuntimeError("rounded coupled norm cap failed")
        after=self.scores.clone()
        after[:,cols]=torch.stack([self.x@new[c].double() for c in cols],dim=1)
        cshort,rshort=self._shortfalls(after)
        if max(cshort,rshort)>self.tol:
            raise RuntimeError("rounded coupled write violates fixed old margin floor")
        changed=[c for c in cols if not torch.equal(old[c],new[c])]
        # All checks before any write. Restore if the tensor write itself fails.
        try:
            for c in changed:weights[:,c].copy_(new[c])
        except Exception:
            for c in cols:weights[:,c].copy_(old[c])
            raise
        self.scores=after
        self.writes+=len(changed);self.transactions+=1
        return dict(columns=changed,requested_columns=cols,scale=scale,
                    margin_scale=margin_scale,norm_scale=norm_scale,
                    content_shortfall=cshort,role_shortfall=rshort,
                    actual_delta_norm=math.sqrt(sum(float((new[c]-old[c]).double().square().sum()) for c in cols)),
                    requested_delta_norm=math.sqrt(sum(float(delta[c].square().sum()) for c in cols)))

    @torch.no_grad()
    def check(self,weights):
        actual=self._table(weights)
        cache=float((actual-self.scores).abs().max())
        if cache>1e-9:
            raise RuntimeError("full-vocabulary score cache/foreign write mismatch")
        c,r=self._shortfalls(actual)
        if max(c,r)>self.tol:
            raise RuntimeError("final fixed margin floor violation")
        return dict(content_shortfall=c,role_shortfall=r,full_table_cache_error=cache,
                    transactions=self.transactions,actual_changed_column_writes=self.writes,
                    protected_rows=len(self.x),vocab=self.shape[1],tolerance=self.tol)
