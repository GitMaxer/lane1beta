"""Fixed question and exposure schedule. Evaluation targets stay in the observer."""
from tools.probes.frontier_lexical import ARMS, CONTROL
from tools.probes.frontier_role_space_panel import lexical_probes, panel


def blocks():
    lex = list(lexical_probes())
    trials = [t for t in panel() if t.task != "order"]
    yield "raw", "stock", lex
    yield "before", "stock", lex
    for a in ARMS:
        yield a, a, [t for t in trials if t.task == "relation" or a in CONTROL]
    yield "after", "transport", [t for t in lex if t.key.endswith(".2")]


SIZE = sum(len(t) for _, _, t in blocks())
