"""Identify a sparse linear structural system from selective clamps."""
from dataclasses import dataclass
import numpy as np
from .experimental import Gap, Query, frozen, setting
from .induction import common_basis


def topological(edges):
    pending = set(range(len(edges)))
    order = []
    while pending:
        roots = sorted(k for k in pending if not any(edges[j, k] for j in pending))
        if not roots:
            raise Gap("cycle", "time_resolved_clamps")
        order.extend(roots)
        pending.difference_update(roots)
    return tuple(order)


def propagate(drives, names, edges, rows):
    """Row convention. For do(j), cut incoming edges and replace z_j."""
    edges = np.asarray(edges)
    state = np.array(drives, dtype=float, copy=True)
    if state.shape != (len(rows), len(names)):
        raise ValueError("one forcing per variable and setting")
    for j in topological(edges):
        state[:, j] += state @ edges[:, j]
        for k, (_, _, fix) in enumerate(rows):
            for name, value in fix:
                if name not in names:
                    raise Gap("unidentified_control", "calibrate_control")
                if name == names[j]:
                    state[k, j] = value
    return state


@dataclass(frozen=True)
class Space:
    spectrum: tuple
    projection: tuple
    profile: tuple
    anchors: tuple

    @property
    def rank(self):
        return len(self.profile[0])

    def project(self, batch):
        points = np.array([np.asarray(x) @ w for x, w in zip(batch.views, self.projection)])
        mean = points.mean(axis=0)
        if np.max(abs(points-mean)) > .03:
            raise Gap("view_conflict", "repeat_with_independent_meter")
        return mean

    def request(self, setup):
        rows = tuple(setting(i, 0, (key, s)) for key in setup.switches
                     for i in self.anchors for s in (-1., 1.))
        return Query("selective_clamps", rows)


def isolate(views):
    matrices, _, vectors, spectrum = common_basis(views)
    rank = int(sum(spectrum >= .9998))
    if not rank:
        raise Gap("no_shared_space", "independent_views")
    if rank > 3 or (len(spectrum) > rank and spectrum[rank] > .95):
        raise Gap("uncertain_dimension", "new_mixture")
    # Q is only a basis. Its coordinates have no intervention meaning yet.
    q = vectors[:, :rank]*np.sqrt(len(vectors))
    projection = tuple(frozen(np.linalg.lstsq(x, q, rcond=.01)[0]) for x in matrices)
    anchors = []
    information = np.eye(rank)*.001
    for _ in range(6):
        leverage = ((q@np.linalg.inv(information))*q).sum(axis=1)
        leverage[anchors] = -1
        i = int(np.argmax(leverage.round(7)))
        anchors.append(i)
        information += np.outer(q[i], q[i])
    return Space(tuple(spectrum.tolist()), projection, frozen(q), tuple(anchors))


@dataclass(frozen=True)
class Structure:
    names: tuple
    weights: tuple
    total: tuple
    edges: tuple

    def decode(self, views):
        return np.array([np.asarray(x) @ w for x, w in zip(views, self.weights)])

    def recover(self, views):
        values = self.decode(views)
        z = values.mean(axis=0)
        if np.max(abs(values-z)) > .03:
            raise Gap("view_conflict", "repeat_with_independent_meter")
        return z

    def drives(self, views):
        z = self.recover(views)
        return z-z@self.edges

    def solve(self, drives, rows):
        return propagate(drives, self.names, self.edges, rows)


def identify(space, clamps):
    """Clamp contrast gives total effects. Midpoints orient the free states."""
    if clamps.target is not None or clamps.rows != space.request(clamps.setup).rows:
        raise ValueError("expected matched signed interventions")
    observed = space.project(clamps).reshape(len(clamps.setup.switches), -1, 2, space.rank)
    q = np.asarray(space.profile)[list(space.anchors)]
    names, directions, axes = [], [], []
    for name, response in zip(clamps.setup.switches, observed):
        differences = (response[:, 1]-response[:, 0])/2
        w = differences.mean(axis=0)
        delta = q-response.mean(axis=1)
        if np.linalg.norm(w) < .02 and np.max(abs(delta)) < .02:
            continue
        if np.linalg.norm(w) < .02 or np.max(abs(differences-w)) > .02:
            raise Gap("unstable_intervention", "repeat_signed_clamp")
        # Q_free - (Q_+ + Q_-)/2 = z_j * w_j
        projected = (delta @ w)/(w @ w)
        axis = np.linalg.lstsq(q, projected, rcond=1e-8)[0]
        if np.max(abs(delta-np.outer(q@axis, w))) > .02:
            raise Gap("nonselective", "isolate_control")
        names.append(name)
        directions.append(w)
        axes.append(axis)
    if (len(names) != space.rank or np.linalg.cond(axes) > 100 or
            np.linalg.cond(directions) > 100):
        raise Gap("missing_direction", "independent_actuator")
    coordinate = np.array(axes).T
    total = np.array(directions) @ coordinate
    if np.max(abs(np.diag(total)-1)) > .02:
        raise Gap("clamp_mismatch", "recalibrate_actuator")
    # Every mediated path is included in T. Only B is a direct adjacency.
    edges = np.eye(space.rank)-np.linalg.inv(total)
    edges[abs(edges) < .015] = 0.
    topological(edges)
    weights = tuple(frozen(w@coordinate) for w in space.projection)
    return Structure(tuple(names), weights, frozen(total), frozen(edges))
