"""Generator and independent hiding step. No imports from the law learner."""
from dataclasses import dataclass
import numpy as np
from hkb.core import Map, Role, Fact

ROLES = ("a", "b", "d")
FLAGS = ("day", "night")


@dataclass(frozen=True)
class Split:
    visible: Map
    hidden: tuple[Fact, ...]
    vocab: dict


def generate(total, seed):
    if total < 1000 or total % 250:
        raise ValueError("use a multiple of 250, at least 1000")
    roles = tuple(Role(r, "node", "node") for r in (*ROLES, "h"))
    roles += (Role("mode", "node", "flag"),)
    kinds = {s: "flag" for s in FLAGS}
    facts, hidden, vocab = [], [], {}
    rng = np.random.default_rng(seed)
    for i in range(total // 250):
        scope = f"area/{i:02d}"
        names = tuple(f"n.{seed}.{i}.{j}" for j in range(50))
        vocab[scope] = names
        kinds.update(dict.fromkeys(names, "node"))
        a, b, d = (rng.permutation(50) for _ in range(3))
        flag = rng.permutation(50) % 2
        heads = np.where(flag == 0, b[a], a[b])
        for j, name in enumerate(names):
            for r, value in zip((*ROLES, "h", "mode"),
                                (names[a[j]], names[b[j]], names[d[j]],
                                 names[heads[j]], FLAGS[flag[j]])):
                row = Fact(name + "-" + r, scope, name, r, value, f"{scope}/{r}")
                (hidden if i >= 2 and r == "h" else facts).append(row)
    visible = Map(kinds, roles, tuple(facts))
    assert len(visible.facts) + len(hidden) == total
    assert all(not visible.lookup(f.scope, f.subject, "h") for f in hidden)
    return Split(visible, tuple(hidden), vocab)
