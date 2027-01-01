"""One learned interaction, a mediated effect, offline replay and withdrawal."""
from io import BytesIO
from hkb import CausalMemory
from .world import World


def demo():
    world = World(9100, "interaction", "combined", switch=True)
    tape = BytesIO()
    memory = CausalMemory().learn(world.rig, world.read, seed=world.seed, archive=tape)
    d = memory.history[-1]
    print(d.status, "exposures", d.exposures)
    print("Source groups", d.independence.groups)
    if not d.accepted:
        return
    print("Equations", d.accepted.equations)
    for check in d.paths:
        print(check.cause, "via", check.via, "context", check.context,
              "predicted", round(check.predicted, 5), "measured", round(check.observed, 5))
    tape.seek(0)
    restored = CausalMemory().replay(world.rig, tape, expected=d.key)
    joint, actions, truth = world.test()
    outcome = restored.counterfactual(joint, actions)
    i = max(range(len(actions)), key=lambda j: abs(outcome.effect[j]))
    print("Largest predicted change", i, actions[i], "factual", outcome.factual[i],
          "predicted", outcome.predicted[i], "held out", (1+truth[i])*joint.target.base[i])
    print("After withdrawal", restored.without(d.independence.audit[0]).resolve(joint.laws))


if __name__ == "__main__":
    demo()
