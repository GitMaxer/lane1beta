"""Polysemy with identical base addresses and source-qualified event rows."""

from __future__ import annotations

import sys

import numpy as np

from . import HMCE, Profile


def demo():
    from ..global_merge.smoke import SHARED

    sys.path.extend(map(str, SHARED))
    from knowledge_core import Cue, Evidence, KnowledgeCore

    k = KnowledgeCore(roles=("term", "meaning"))
    memory = HMCE(k)
    x = np.ones(64)
    meanings = {
        "atomic nucleus": ("physics", "micro"),
        "OS kernel": ("computing", "component"),
        "central argument": ("rhetoric", "meta"),
    }
    k.add_anchor("ядро", x)
    for name in meanings:
        k.add_anchor(name, x)
        for group in ("first", "second"):
            k.observe(
                Evidence(
                    "demo",
                    name + group,
                    name,
                    group,
                    group,
                    -1,
                    "append",
                    (("term", "ядро"), ("meaning", name)),
                )
            )
    for name, (domain, tag) in meanings.items():
        p = Profile({"core": 1, tag: 1}, domain={domain}, confidence=1)
        memory.annotate("demo", name, "meaning", p)

    refs = (("a", "first"), ("b", "second"))
    for event, group in refs:
        k.observe_cue("demo", "q", "term", "ядро", event, group)
    cues = (Cue("term", "ядро", refs, "q"),)
    first = memory.query("demo", cues, "meaning", x)
    print("UKC", first.answer.status, "HMCE", first.status, first.question)
    for domain, _ in meanings.values():
        reply = Profile(domain={domain})
        choice = memory.query("demo", cues, "meaning", x, reply)
        print(domain, "->", choice.hypothesis, "UKC", choice.answer.status)


if __name__ == "__main__":
    demo()
