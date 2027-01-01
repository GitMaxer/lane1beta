"""A shared residual coordinate is a predictor, never an observed map relation."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np
from .core import digest
from .panels import Origin, Panel, compare


class Joint:
    """The first law supplies a target. Its reading can be physically absent."""
    def __init__(self, laws, cases):
        cases = tuple(cases)
        self.laws = tuple(laws)
        heads = {law.head for law in self.laws}
        if len(heads) != len(self.laws) or len(heads) < 3 or any(
                heads.intersection(l.operator.inputs) or
                heads.intersection(k for k, _ in l.conditions) for l in self.laws):
            raise ValueError("need distinct heads independent of the premise roles")
        self.target, *aux = (Panel(law, cases) for law in self.laws)
        self.aux = tuple(aux)
        if any(a.blind for a in aux):
            raise ValueError("missing auxiliary observation")
        self.origin = self.target.origin  # includes all numeric roles and their lineage
        self.key = digest([a.key for a in (self.target, *aux)])
        self.x = tuple(zip(*(a.ratio for a in aux)))
        # Guard against common declared instruments, including different fact IDs
        # with shared upstream lineage, and explicitly correlated head errors.
        visible = aux if self.target.blind else [self.target, *aux]
        groups = [frozenset().union(*(p.head_groups for p in panel.points)) for panel in visible]
        self.linked = any(a & b for a, b in combinations(groups, 2))
        # Intervention studies also require independent instrumentation for
        # physical settings. Keep this stricter condition separate from U07.
        output_groups = frozenset().union(*groups)
        self.settings_linked = False
        observed_roles = set()
        for case, row in zip(cases, zip(*(p.points for p in visible))):
            layer, scope, subject, _ = case
            corr = row[0].assessment.correlations
            ix = [corr.facts.index(p.assessment.readings[-1].fact) for p in row]
            self.linked |= any(corr.matrix[i][j] != 0 for i, j in combinations(ix, 2))
            for role in layer.world.schema.keys() - heads:
                for f in layer.world.lookup(scope, subject, role):
                    observed_roles.add(role)
                    m = layer.readings.get(f.key)
                    if m and (f.source in output_groups or output_groups.intersection(m.lineage)):
                        self.settings_linked = True
                    if f.key in corr.facts:
                        j = corr.facts.index(f.key)
                        self.settings_linked |= any(corr.matrix[i][j] != 0 for i in ix)
        self.observed_roles = frozenset(observed_roles)


@dataclass(frozen=True)
class Coordinate:
    laws: tuple
    origin: Origin
    key: str
    direction: tuple
    intercept: float
    slope: float
    fraction: float
    status: str

    def project(self, panel):
        if panel.laws != self.laws:
            raise ValueError("incorrect law versions or order")
        return (np.asarray(panel.x)-1)@self.direction

    def ratio(self, panel):
        return 1+self.intercept+self.slope*self.project(panel)

    def audit(self, first, second):
        origin = self.origin
        checks, state = [], self.status
        for panel in (first, second):
            if panel.target.blind or panel.laws != self.laws:
                raise ValueError("invalid joint audit")
            origin = origin.separate(panel.origin)
            if panel.linked:
                state = "dependent"
            checks.append(compare(panel.target, self.ratio(panel)))
        if state == "proposed":
            state = "conditional" if all(c.passed for c in checks) else "rejected"
        key = digest([self.key, first.key, second.key, state])
        return Transfer(self, state, origin, key, tuple(checks))


@dataclass(frozen=True)
class Transfer:
    coordinate: Coordinate
    status: str
    origin: Origin
    key: str
    checks: tuple

    def predict(self, panel):
        if not panel.target.blind or panel.laws != self.coordinate.laws:
            raise ValueError("expected an absent target and the same law versions")
        self.origin.separate(panel.origin)
        base = np.array(panel.target.base)
        if self.status != "conditional" or panel.linked:
            return base
        return base*self.coordinate.ratio(panel)


def infer_coordinate(train, *, single=False):
    """SVD sees auxiliary residuals only. The target calibrates the readout."""
    if train.target.blind or len(train.x) < 8:
        raise ValueError("need observed training targets")
    x = np.asarray(train.x)-1
    y = np.asarray(train.target.ratio)-1
    centered = x-x.mean(axis=0)
    _, s, axes = np.linalg.svd(centered, full_matrices=False)
    fraction = float(s[0]**2/(s@s)) if s[0] > 0 else 0.
    if single:
        norms = np.linalg.norm(centered, axis=0)
        corr = abs(centered.T@(y-y.mean()))/np.maximum(1e-14, norms)
        direction = np.eye(x.shape[1])[corr.argmax()]
    else:
        direction = axes[0]
        if direction[np.argmax(abs(direction))] < 0:
            direction = -direction
    z = x@direction
    design = np.column_stack((np.ones(len(z)), z))
    coef, _, rank, _ = np.linalg.lstsq(design, y, rcond=1e-10)
    state = "proposed"
    if train.linked:
        state = "dependent"
    elif rank < 2 or (not single and (fraction < .8 or (abs(direction) >= .25).sum() < 2)):
        state = "insufficient"
    origin = train.origin.merge(Origin(frozenset(g for law in train.laws for g in law.sources),
                                       frozenset(), frozenset()))
    key = digest([train.key, single, direction.tolist(), coef.tolist()])
    return Coordinate(train.laws, origin, key, tuple(direction.tolist()), *coef.tolist(),
                      fraction, state)
