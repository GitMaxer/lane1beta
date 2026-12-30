"""RFC28 retrospective locality diagnostics; no re-ranking, fitting, or policy hook.

Consumes the independently replayed report in memory. Geometry and qualified
coverage are separated, and thresholds are the immutable RFC28 constants.
"""
import numpy as np
from ranking import BUDGET, CERT_RADIUS, MODES, HOLD, INTERIOR, ROLES, shell

def coverage(X, V, Q, qualified):
    X = np.asarray(X)
    V, Q = np.asarray(V), np.asarray(Q)
    qualified = np.asarray(qualified)
    if (X.ndim != 2 or not np.isfinite(X).all()
        or V.ndim != 1 or Q.ndim != 1 or not len(V) or not len(Q)
        or V.dtype.kind not in "iu" or Q.dtype.kind not in "iu"
        or not ((V >= 0).all() and (V < len(X)).all() and (Q >= 0).all() and (Q < len(X)).all())
        or len(set(V.tolist())) != len(V) or len(set(Q.tolist())) != len(Q)
        or set(V.tolist()) & set(Q.tolist())
        or qualified.dtype.kind != "b" or qualified.shape != V.shape):
        raise ValueError("invalid disjoint geometry or validator flags")
    # Identical arithmetic to the frozen L1 certificate metric.
    d = np.sum(np.abs(X[Q,None] - X[V][None,:]), axis=2) / BUDGET
    geometric = (d <= CERT_RADIUS).any(axis=1)
    qualified_cover = (d[:,qualified] <= CERT_RADIUS).any(axis=1)
    nearest = d.min(axis=1)
    nearest_q = d[:,qualified].min(axis=1) if qualified.any() else None
    return geometric, qualified_cover, nearest, nearest_q

def audit(report):
    X,A,V,Q = shell()
    hold = [r for r in report["rows"] if r["seed"] in HOLD]
    if sorted(r["seed"] for r in hold) != sorted(HOLD):
        raise ValueError("missing or duplicate held seed")
    out = {}
    for mode in MODES:
        totals = dict(candidates=0, any_panel=0, qualified_cover=0,
                      validators=0, qualified_validators=0, selections=0,
                      geometric_void=0, local_quality_failure=0, local_certificate=0)
        rows = []
        for r in hold:
            if (r["shell"]["anchor_indices"] != A.tolist()
                or r["shell"]["panel_indices"] != V.tolist()
                or r["shell"]["candidate_count"] != len(Q)):
                raise ValueError("different shell split")
            for s in INTERIOR:
                state = r["report"][s]
                panel = state["validation"][mode]
                if not np.array_equal(np.asarray([p["u"] for p in panel]), X[V]):
                    raise ValueError("different panel geometry")
                flags = np.asarray([p["qualified"] for p in panel])
                g,c,n,nq = coverage(X,V,Q,flags)
                totals["candidates"] += len(Q)
                totals["any_panel"] += int(g.sum())
                totals["qualified_cover"] += int(c.sum())
                totals["validators"] += len(V)
                totals["qualified_validators"] += int(flags.sum())
                for role in ROLES:
                    p = state["roles"][role]["modes"][mode]["plan"]
                    idx = p["index"]
                    if type(idx) is not int or idx not in Q or not np.array_equal(p["u"],X[idx]):
                        raise ValueError("invalid selected shell point")
                    j = int(np.flatnonzero(Q == idx)[0])
                    if type(p["certificate"]) is not bool or p["certificate"] != bool(c[j]):
                        raise ValueError("recorded certificate differs")
                    kind = "local_certificate" if c[j] else "local_quality_failure" if g[j] else "geometric_void"
                    totals[kind] += 1
                    totals["selections"] += 1
                    rows.append(dict(seed=r["seed"],state=s,role=role,index=idx,
                                     classification=kind,nearest_any=float(n[j]),
                                     nearest_qualified=None if nq is None else float(nq[j]),
                                     anchor_trust=p["trusted"]))
        out[mode] = dict(totals=totals,selected=rows)
    return dict(radius=CERT_RADIUS,budget=BUDGET,held=out,
                runtime_promotion=False,retrospective_only=True)
