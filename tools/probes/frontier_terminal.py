"""Exploratory teaching ablation. Free speech keeps the previous two phases."""
from tools.probes.frontier_episode_panel import lessons, panel

ARMS = ("stock", "bound")


def training_query(query, pause, position):
    if type(position) is not int or position not in (0, 1, 2):
        raise ValueError("unexpected teaching position")
    return query if position < 2 else query.new_tensor(pause)*query.norm()


def blocks():
    lex = list(lessons())
    tests = [t for t in panel() if t.task in ("silence", "two") or
             t.task == "relation" and int(t.key[-1]) == (int(t.source)+1)%3]
    yield "raw", "stock", lex
    yield "before", "bound", lex
    for a in ARMS:
        yield a, a, tests
    yield "after", "bound", lex


SIZE = sum(len(ts) for _, _, ts in blocks())
