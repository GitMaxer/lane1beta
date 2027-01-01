"""Follow a single observational ambiguity through distinct causal worlds."""
import json
from hkb import ground, plan_interventions
from .chamber import Chamber, ROLES, STRESS


def demo(seed=8100):
    rig = Chamber(seed)
    study = ground(rig.train, ROLES)
    print("R²", {a.role: round(a.score, 6) for a in study.contenders})
    plan = plan_interventions(study, 3, seed=seed)
    for kind in ("temperature", "amount", "volume", "proxy", "meter", "pickup",
                 "dual", "mixed", STRESS, "persistent_pickup"):
        read = rig.reader(kind)
        initial = plan.audit(read)
        result = initial.recheck(read) if initial.revision else initial
        print(kind, initial.status, "->", result.status)
        if kind == "temperature":
            a = result.anchor
            print("Anchor", a.role, a.unit, "power", a.power, "support", result.revision.domain)
            for c in initial.checks[:5]:
                print(c.request.role or c.request.kind, c.state,
                      "ΔP/P0", round(c.delta[0], 4), "ref", round(c.reference_delta[0], 4))
            test, y, masked, x = rig.test(kind)
            print(json.dumps(dict(predicted_Pa=result.predict(test)[0], measured_Pa=y[0],
                                  estimated_K=result.estimate(masked)[0], true_K=x[0]),
                             indent=2, allow_nan=False))


if __name__ == "__main__":
    demo()
